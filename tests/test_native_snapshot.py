"""Deterministic interleavings of cache publishers and a run's executable copy.

The executable fixtures identify their generation. Solver arithmetic is tested
separately against the real compiled benchmark.
"""
import hashlib
import json
import os
import pathlib
import subprocess
import sys
import tempfile
import unittest

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[1]))
import repro_pipeline as pipeline


class NativeSnapshot(unittest.TestCase):
    def setUp(self):
        self.temporary = tempfile.TemporaryDirectory()
        self.base = pathlib.Path(self.temporary.name).resolve()
        self.root = self.base/'cache'
        self.work = self.base/'run'
        self.root.mkdir()
        self.work.mkdir()
        (self.root/'cpp_bench').symlink_to('binary_current/cpp_bench')

    def tearDown(self):
        self.temporary.cleanup()

    def generation(self, name):
        deps = self.root/('build.'+name)
        binary = self.root/('bin.'+name)
        (deps/'install/include').mkdir(parents=True)
        (binary/'source').mkdir(parents=True)
        (deps/'versions.txt').write_text('fixture dependency generation '+name+'\n')
        (deps/'build_provenance.json').write_text(json.dumps({'generation':name, 'dependencies':{}}))
        (deps/'install/include/fixture.hpp').write_text('header generation '+name+'\n')
        (binary/'source/fixture.cpp').write_text('source generation '+name+'\n')
        executable = binary/'cpp_bench'
        executable.write_text('#!'+sys.executable+'\nprint('+repr(name)+')\n')
        executable.chmod(0o755)
        inputs = [deps/'versions.txt', deps/'build_provenance.json',
                  deps/'install/include/fixture.hpp', binary/'source/fixture.cpp']
        metadata = dict(schema=2, binary_generation=str(binary), dependency_generation=str(deps),
                        binary_sha256=pipeline.sha(executable),
                        dependency_manifest_sha256=pipeline.sha(deps/'versions.txt'),
                        dependency_provenance_sha256=pipeline.sha(deps/'build_provenance.json'),
                        inputs={str(path):pipeline.sha(path) for path in inputs})
        (binary/'binary_manifest.json').write_text(json.dumps(metadata))
        return binary, deps

    def publish(self, binary, deps):
        with pipeline.native_cache_lock(self.root):
            for pointer, target in (('binary_current',binary), ('current',deps)):
                temp = self.root/(pointer+'.pending')
                temp.symlink_to(target.name, target_is_directory=True)
                os.replace(temp, self.root/pointer)

    def receipt(self, binary, deps):
        path = self.work/'native_build_receipt.json'
        path.write_text(json.dumps(dict(schema=1, binary_generation=str(binary),
            dependency_generation=str(deps), binary_manifest_sha256=pipeline.sha(binary/'binary_manifest.json'),
            binary_sha256=pipeline.sha(binary/'cpp_bench'))))
        return path

    def test_later_cache_publish_cannot_change_execution_or_provenance(self):
        first, first_deps = self.generation('A')
        self.publish(first, first_deps)
        snapshot = pipeline.snapshot_native_build(self.root, self.work, self.receipt(first, first_deps))
        second, second_deps = self.generation('B')
        self.publish(second, second_deps)
        # This is the old failure mode: the public cache executable now runs B.
        self.assertEqual(subprocess.check_output([self.root/'cpp_bench'], text=True).strip(), 'B')
        pipeline.validate_native_snapshot(snapshot)
        self.assertEqual(subprocess.check_output([snapshot['executable']], text=True).strip(), 'A')
        self.assertEqual((self.work/'native_versions.txt').read_bytes(),
                         (first_deps/'versions.txt').read_bytes())
        copied = json.loads((self.work/'native_binary.json').read_text())
        self.assertEqual(copied['dependency_generation'], str(first_deps))

    def test_build_receipt_survives_a_publish_before_the_snapshot(self):
        first, first_deps = self.generation('A')
        receipt = self.receipt(first, first_deps)
        second, second_deps = self.generation('B')
        self.publish(second, second_deps)
        snapshot = pipeline.snapshot_native_build(self.root, self.work, receipt)
        self.assertEqual(snapshot['source_binary_generation'], str(first))
        self.assertEqual(subprocess.check_output([snapshot['executable']], text=True).strip(), 'A')

    def test_busy_cache_lock_is_not_removed(self):
        first, deps = self.generation('A')
        receipt = self.receipt(first, deps)
        (self.root/'.build_lock').mkdir()
        with self.assertRaisesRegex(RuntimeError, 'busy'):
            pipeline.snapshot_native_build(self.root, self.work, receipt)
        self.assertTrue((self.root/'.build_lock').is_dir())

    def test_changed_bound_header_rejects_snapshot(self):
        first, deps = self.generation('A')
        receipt = self.receipt(first, deps)
        (deps/'install/include/fixture.hpp').write_text('changed after compilation\n')
        with self.assertRaisesRegex(RuntimeError, 'build input changed'):
            pipeline.snapshot_native_build(self.root, self.work, receipt)

    def test_changed_run_owned_executable_rejects_execution(self):
        first, deps = self.generation('A')
        snapshot = pipeline.snapshot_native_build(self.root, self.work, self.receipt(first, deps))
        pathlib.Path(snapshot['executable']).write_text('changed after snapshot\n')
        with self.assertRaisesRegex(RuntimeError, 'snapshot changed'):
            pipeline.validate_native_snapshot(snapshot)


if __name__ == '__main__':
    unittest.main()
