import hashlib
import json
from pathlib import Path
import sys
import tempfile
import unittest

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import export_problems
import repro_report


class Reporting(unittest.TestCase):
    def row(self):
        return {'status': 'ok', 'n_expected': 2, 'n_attempted': 2, 'n_ok': 2, 'warmup_failed': 0,
                'attempts': [{'ms': 1.0, 'status': 'ok', 'objective': -1.},
                             {'ms': 2.0, 'status': 'ok', 'objective': -1.}],
                'median_ms': 1.5, 'p99_ms': 2.0}

    def test_mixed_success_cannot_be_reported_as_success(self):
        row = self.row()
        row.update(n_ok=1, n_failed=1)
        result = repro_report.timing_row('python', 'qp', 'solver', row)
        self.assertFalse(result['complete_valid_attempts'])
        self.assertIsNone(result['median_ms'])

    def test_legacy_last_success_is_insufficient(self):
        row = {'status': 'ok', 'median_ms': 1.0, 'n': 100}
        self.assertIsNone(repro_report.timing_row('python', 'qp', 'solver', row)['median_ms'])

    def test_missing_attempts_cannot_pass(self):
        row = self.row()
        row['attempts'].pop()
        self.assertFalse(repro_report.timing_row('python', 'qp', 'solver', row)['complete_valid_attempts'])

    def test_short_run_cannot_redefine_expected_count(self):
        row = self.row()
        row['n_expected'] = 100
        result = repro_report.timing_row('python', 'qp', 'solver', row)
        self.assertEqual(result['n_expected'], 100)
        self.assertEqual(result['n_attempted'], 2)
        self.assertFalse(result['complete_valid_attempts'])
        self.assertIsNone(result['median_ms'])

    def test_failed_raw_attempt_overrides_inconsistent_summary(self):
        row = self.row()
        row['attempts'][0]['status'] = 'not_found'
        self.assertFalse(repro_report.timing_row('python', 'qp', 'solver', row)['complete_valid_attempts'])

    def test_failed_warmup_excludes_summary(self):
        row = self.row()
        row['warmup_failed'] = 1
        self.assertIsNone(repro_report.timing_row('python', 'qp', 'solver', row)['median_ms'])

    def test_manifest_hash_prevents_stale_or_tampered_input(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            artifact = root / 'results.json'
            artifact.write_text(json.dumps({'instances': {'qp': {'rows': {'s': self.row()}}}}))
            digest = hashlib.sha256(artifact.read_bytes()).hexdigest()
            (root / 'run_manifest.json').write_text(json.dumps({'profile': 'smoke', 'state': 'running',
                'stages': {'python': {'state': 'ok', 'sha256': digest}}}))
            # Old success record must not authorize modified data.
            artifact.write_text(artifact.read_text() + ' ')
            report = repro_report.produce(root, root / 'out')
            self.assertEqual(report['rows'], [])
            self.assertEqual(report['unavailable_artifacts'][0]['reason'], 'artifact differs from manifest hash')

    def test_finite_residual_and_success_remain_separate(self):
        row = self.row()
        row['rel_ineq_violation'] = 0.1
        result = repro_report.timing_row('python', 'qp', 'solver', row)
        self.assertTrue(result['complete_valid_attempts'])
        self.assertEqual(result['max_rel_ineq_violation'], 0.1)


class Export(unittest.TestCase):
    def problem(self):
        return dict(P_dense=np.array([[2., 0.25], [0.25, 3.]]),
                    q=np.array([1./3, -np.pi]), A_dense=np.array([[1., 1.]]),
                    b=np.array([1.]), G_dense=-np.eye(2), h=np.zeros(2))

    def test_export_roundtrip_preserves_all_finite_doubles(self):
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / 'instance.txt'
            problem = self.problem()
            rec = export_problems.dump(path, problem)
            values = path.read_text().split()
            self.assertEqual(list(map(int, values[:3])), [2, 1, 2])
            observed = np.asarray(list(map(float, values[3:])))
            expected = np.concatenate([problem[k].ravel() for k in ('P_dense', 'q', 'A_dense', 'b', 'G_dense', 'h')])
            self.assertTrue(np.array_equal(observed, expected))
            self.assertEqual(rec['sha256'], hashlib.sha256(path.read_bytes()).hexdigest())

    def test_export_never_overwrites_an_existing_instance(self):
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / 'instance.txt'
            path.write_bytes(b'historical sentinel\n')
            with self.assertRaises(FileExistsError):
                export_problems.dump(path, self.problem())
            self.assertEqual(path.read_bytes(), b'historical sentinel\n')

    def test_nonfinite_export_is_rejected_before_file_creation(self):
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / 'instance.txt'
            problem = self.problem()
            problem['q'][0] = np.nan
            with self.assertRaises(ValueError):
                export_problems.dump(path, problem)
            self.assertFalse(path.exists())


if __name__ == '__main__':
    unittest.main()
