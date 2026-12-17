"""Regression tests for orchestration failures, independent of solver installs."""
import json
import os
import pathlib
import signal
import subprocess
import sys
import tempfile
import unittest
from unittest.mock import patch

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[1]))
import repro_pipeline as pipeline


class PipelineHardening(unittest.TestCase):
    def test_atomic_manifest_keeps_previous_bytes_on_serialization_failure(self):
        with tempfile.TemporaryDirectory() as directory:
            root = pathlib.Path(directory)
            path = root / 'manifest.json'
            path.write_text('{"state":"old"}\n')
            before = path.read_bytes()
            with self.assertRaises(ValueError):
                pipeline.atomic_json(path, {'invalid': float('nan')})
            self.assertEqual(path.read_bytes(), before)
            self.assertEqual(list(root.iterdir()), [path])

    def test_strict_json_rejects_overflow_and_duplicate_keys(self):
        with tempfile.TemporaryDirectory() as directory:
            path = pathlib.Path(directory) / 'artifact.json'
            for content in ('{"x":1e9999}', '{"x":NaN}', '{"x":1,"x":2}'):
                with self.subTest(content=content):
                    path.write_text(content)
                    with self.assertRaises(ValueError):
                        pipeline.strict_json(path)

    def test_cpu_parser(self):
        self.assertEqual(pipeline.parse_cpu_list('2,4-6,5'), [2, 4, 5, 6])
        for value in ('', '-1', '5-3', '2,,3', '1;2', '0-999999999'):
            with self.subTest(value=value), self.assertRaises(ValueError):
                pipeline.parse_cpu_list(value)

    def fixture(self, root):
        source = root / 'source'
        source.mkdir()
        (source / 'results.json').write_text('{"historical": true}\n')
        (source / 'run_bench.py').write_text('raise SystemExit(3)\n')
        return source, root / 'new_run'

    def clean_env(self):
        return patch.dict(os.environ, {'QPBENCH_REQUIRE_LOCK':'0', 'QPBENCH_CPUS':'',
                                      'QPBENCH_STAGE_TIMEOUT':''}, clear=False)

    def test_disallowed_cpu_is_a_recorded_preflight_failure(self):
        with tempfile.TemporaryDirectory() as directory:
            source, work = self.fixture(pathlib.Path(directory))
            with patch.object(pipeline, 'HERE', source), self.clean_env(), \
                    patch.object(pipeline, 'affinity', return_value=[2, 4]), \
                    patch.dict(os.environ, {'QPBENCH_CPUS':'2,3'}), \
                    patch.object(pipeline.shutil, 'which', return_value='/usr/bin/taskset'):
                self.assertEqual(pipeline.run(work, profile='smoke'), 2)
            record = json.loads((work / 'run_manifest.json').read_text())
            self.assertEqual(record['state'], 'failed')
            self.assertEqual(record['stages']['preflight']['state'], 'failed')
            self.assertEqual(set(record['stages']), set(pipeline.PLAN))
            self.assertTrue(all(row['state'] == 'blocked' for name, row in record['stages'].items()
                                if name != 'preflight'))
            self.assertTrue(record['historical_artifacts_unchanged'])

    def test_missing_strict_lock_fails_before_solver_processes(self):
        with tempfile.TemporaryDirectory() as directory:
            source, work = self.fixture(pathlib.Path(directory))
            with patch.object(pipeline, 'HERE', source), self.clean_env(), \
                    patch.dict(os.environ, {'QPBENCH_REQUIRE_LOCK':'1', 'QPBENCH_PYTHON_LOCK':''}), \
                    patch.object(pipeline, 'run_command') as process:
                self.assertEqual(pipeline.run(work, profile='smoke'), 2)
                process.assert_not_called()
            record = json.loads((work / 'run_manifest.json').read_text())
            self.assertIn('lock', record['reason'])
            self.assertFalse(record['historical_reproduction'])

    def test_interruption_records_active_and_unstarted_stages(self):
        with tempfile.TemporaryDirectory() as directory:
            source, work = self.fixture(pathlib.Path(directory))
            with patch.object(pipeline, 'HERE', source), self.clean_env(), \
                    patch.object(pipeline, 'run_command',
                                 side_effect=pipeline.RunInterrupted(signal.SIGTERM)):
                self.assertEqual(pipeline.run(work, profile='smoke'), 143)
            record = json.loads((work / 'run_manifest.json').read_text())
            self.assertEqual(record['state'], 'interrupted')
            self.assertEqual(record['stages']['python']['state'], 'interrupted')
            self.assertEqual(record['stages']['native']['state'], 'blocked')
            self.assertTrue(record['historical_artifacts_unchanged'])
            self.assertFalse(any(row['state'] in ('queued', 'running')
                                 for row in record['stages'].values()))

    def test_failed_stages_keep_manifest_and_explicit_optional_skips(self):
        with tempfile.TemporaryDirectory() as directory:
            source, work = self.fixture(pathlib.Path(directory))
            with patch.object(pipeline, 'HERE', source), self.clean_env(), \
                    patch.object(pipeline, 'run_command', return_value=7):
                self.assertEqual(pipeline.run(work, profile='smoke'), 1)
            record = json.loads((work / 'run_manifest.json').read_text())
            self.assertEqual(record['state'], 'partial')
            self.assertEqual(record['kind'], 'smoke_validation')
            self.assertFalse(record['timing_claims_allowed'])
            self.assertEqual(record['stages']['native_build']['state'], 'blocked')
            self.assertEqual(record['stages']['gpu']['state'], 'skipped')
            self.assertEqual(record['stages']['urdf']['state'], 'skipped')
            self.assertEqual(record['stages']['report']['state'], 'failed')

    def test_source_drift_invalidates_run(self):
        with tempfile.TemporaryDirectory() as directory:
            source, work = self.fixture(pathlib.Path(directory))
            def process(*args, **kwargs):
                (source / 'run_bench.py').write_text('raise SystemExit(9)\n')
                return 7
            with patch.object(pipeline, 'HERE', source), self.clean_env(), \
                    patch.object(pipeline, 'run_command', side_effect=process):
                self.assertEqual(pipeline.run(work, profile='smoke'), 2)
            record = json.loads((work / 'run_manifest.json').read_text())
            self.assertFalse(record['sources_unchanged'])
            self.assertIn('sources changed', record['reason'])

    def test_existing_directory_has_no_side_effects(self):
        with tempfile.TemporaryDirectory() as directory:
            path = pathlib.Path(directory) / 'results.json'
            path.write_bytes(b'original experimental bytes\n')
            with self.assertRaises(FileExistsError):
                pipeline.run(directory, profile='smoke')
            self.assertEqual(path.read_bytes(), b'original experimental bytes\n')
            self.assertEqual(list(path.parent.iterdir()), [path])

    def native_pipeline_fixture(self, directory, profile, *, incorrect_warmup=False):
        """Run the real publication/validation path with injected native output."""
        source, work = self.fixture(pathlib.Path(directory))
        native = pathlib.Path(directory) / 'native'
        (native / 'current').mkdir(parents=True)
        (native / 'versions.txt').write_text('fixture dependency manifest\n')
        (native / 'current/build_provenance.json').write_text('{}\n')
        (native / 'binary_manifest.json').write_text('{}\n')
        seen_native_env = []

        def process(argv, *, cwd, env, stdout, stderr, timeout):
            if len(argv) > 1 and pathlib.Path(argv[1]).name == 'export_problems.py':
                exported = pathlib.Path(argv[argv.index('--outdir') + 1])
                exported.mkdir()
                horizons = argv[argv.index('--horizons') + 1].split(',')
                for name in ['wbc_id'] + ['srbd_mpc_condensed_N' + n for n in horizons]:
                    (exported / (name + '.txt')).write_text('fixture QP\n')
                return 0
            if argv[0] == 'bash':
                return 0
            if pathlib.Path(argv[0]).name == 'cpp_bench':
                count = int(argv[1])
                warmup = 0 if incorrect_warmup else int(env['QPBENCH_NATIVE_WARMUP'])
                seen_native_env.append(env['QPBENCH_NATIVE_WARMUP'])
                attempt = {'ok': True, 'status': 'ok', 'ms': 0.1}
                rows = []
                for filename in argv[2:]:
                    for solver in pipeline.NATIVE_CONFIGURATIONS:
                        hot = solver in ('qpOASES_hotstart', 'qpOASES_mpc_hotstart')
                        rows.append(dict(instance=pathlib.Path(filename).stem,
                            solver=solver, n_expected=count, n_attempted=count,
                            n_ok=count, n_failed=0, n_unattempted=0,
                            status='ok', warmup_failed=0,
                            attempts=[dict(attempt) for _ in range(count)],
                            warmup=[dict(attempt) for _ in range(warmup)],
                            initialization=[dict(attempt)] if hot else []))
                        if hot:
                            record = rows[-1]
                            for i, entry in enumerate(record['warmup'] + record['attempts']):
                                entry['linear_term_index'] = i
                            record['paired_reset'] = dict(record, solver=solver + '_paired_reset',
                                                          initialization=[])
                            record['pair_quality'] = {'n_paired': count, 'complete': True}
                json.dump(rows, stdout)
                return 0
            return 7  # Unrelated stages intentionally fail; they are not the fixture's subject.

        with patch.object(pipeline, 'HERE', source), self.clean_env(), \
                patch.dict(os.environ, {'QPBENCH_NATIVE_WARMUP':'0'}), \
                patch.object(pipeline, 'snapshot_native_build',
                             return_value={'executable':str(native/'cpp_bench')}), \
                patch.object(pipeline, 'validate_native_snapshot'), \
                patch.object(pipeline, 'run_command', side_effect=process):
            self.assertEqual(pipeline.run(work, profile=profile, native_root=native), 1)
        return json.loads((work / 'run_manifest.json').read_text()), work, seen_native_env

    def test_full_profile_overrides_inherited_zero_native_warmups(self):
        with tempfile.TemporaryDirectory() as directory:
            record, work, seen = self.native_pipeline_fixture(directory, 'full')
            self.assertEqual(seen, ['3'])
            self.assertEqual(record['protocol']['native_warmup'], 3)
            self.assertEqual(record['stages']['native']['state'], 'ok')
            rows = json.loads((work / 'cpp_results.json').read_text())
            self.assertTrue(all(len(row['warmup']) == 3 for row in rows))
            self.assertTrue(all(len(row['initialization']) ==
                (1 if row['solver'].endswith('_hotstart') else 0) for row in rows))

    def test_native_success_with_wrong_warmup_count_is_not_published(self):
        with tempfile.TemporaryDirectory() as directory:
            record, work, seen = self.native_pipeline_fixture(
                directory, 'smoke', incorrect_warmup=True)
            self.assertEqual(seen, ['1'])
            self.assertEqual(record['protocol']['native_warmup'], 1)
            self.assertEqual(record['stages']['native']['state'], 'failed')
            self.assertIn('warmup count', record['stages']['native']['reason'])
            self.assertFalse((work / 'cpp_results.json').exists())
            self.assertTrue((work / 'cpp_results.json.partial').exists())

    def test_failed_hot_initialization_is_distinct_from_missing_warmups(self):
        row = dict(solver='qpOASES_hotstart', status='not_found',
                   n_attempted=0, warmup=[], warmup_failed=1,
                   initialization=[{'ok':False}])
        pipeline.validate_native_warmup(row, 3)
        row['initialization'] = []
        with self.assertRaisesRegex(ValueError, 'initialization count'):
            pipeline.validate_native_warmup(row, 3)

    def test_failed_hot_warmup_can_stop_the_chain_early(self):
        row = dict(solver='qpOASES_mpc_hotstart', status='not_found',
                   n_attempted=0, warmup=[{'ok':False}], warmup_failed=1,
                   initialization=[{'ok':True}])
        pipeline.validate_native_warmup(row, 3)
        row['n_attempted'] = 1
        with self.assertRaises(ValueError):
            pipeline.validate_native_warmup(row, 3)

    def test_python_short_success_is_not_published_as_the_full_protocol(self):
        with tempfile.TemporaryDirectory() as directory:
            source, work = self.fixture(pathlib.Path(directory))

            def process(argv, **kwargs):
                if len(argv) > 1 and pathlib.Path(argv[1]).name == 'run_bench.py':
                    horizons = argv[argv.index('--horizons') + 1].split(',')
                    names = [f'srbd_mpc_{form}_N{n}' for n in horizons
                             for form in ('sparse', 'condensed')] + ['wbc_id']
                    value = dict(env={'available_solvers':list(pipeline.EXPECTED_SOLVERS)}, instances={})
                    for name in names:
                        expected = 400 if name == 'wbc_id' else 100
                        value['instances'][name] = {'rows':{solver:dict(
                            n_expected=expected, n_attempted=2, n_ok=2, n_failed=0,
                            n_unattempted=expected-2, warmup_failed=0, status='ok',
                            attempts=[{'status':'ok'}, {'status':'ok'}])
                            for solver in pipeline.EXPECTED_SOLVERS}}
                    pathlib.Path(argv[argv.index('--out') + 1]).write_text(json.dumps(value))
                    return 0
                return 7

            with patch.object(pipeline, 'HERE', source), self.clean_env(), \
                    patch.object(pipeline, 'run_command', side_effect=process):
                self.assertEqual(pipeline.run(work, profile='full'), 1)
            record = json.loads((work/'run_manifest.json').read_text())
            self.assertEqual(record['protocol']['python_repeats'], 100)
            self.assertEqual(record['protocol']['python_wbc_repeats'], 400)
            self.assertEqual(record['stages']['python']['state'], 'failed')
            self.assertIn('incomplete Python record', record['stages']['python']['reason'])
            self.assertFalse((work/'results.json').exists())
            self.assertTrue((work/'results.json.partial').exists())

    def test_python_expected_count_and_unattempted_count_must_match_protocol(self):
        row = dict(n_expected=2, n_attempted=2, n_ok=2, n_failed=0,
                   warmup_failed=0, status='ok', attempts=[{'status':'ok'}]*2)
        with self.assertRaisesRegex(ValueError, 'selected protocol'):
            pipeline.validate_python_attempts(row, 100)
        row.update(n_expected=100, status='partial_failure')
        with self.assertRaisesRegex(ValueError, 'attempt accounting'):
            pipeline.validate_python_attempts(row, 100)
        row['n_unattempted'] = 98
        pipeline.validate_python_attempts(row, 100)


if __name__ == '__main__':
    unittest.main()
