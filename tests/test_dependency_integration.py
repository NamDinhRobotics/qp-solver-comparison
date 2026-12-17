"""Exercise the actual build scripts with local Git repositories and CMake/C++ fixtures.

These tests verify orchestration and publication, not solver arithmetic. The
separate native integration test uses the real compiler and three real solvers.
"""
import json
import os
import pathlib
import shutil
import subprocess
import sys
import tempfile
import unittest

HERE = pathlib.Path(__file__).resolve().parents[1]
DEPENDENCIES = {
    'eigen': ('https://gitlab.com/libeigen/eigen.git', 'EIGEN_REF', 'Eigen/Core'),
    'qpmad': ('https://github.com/asherikov/qpmad.git', 'QPMAD_REF', 'include/qpmad/solver.h'),
    'qpOASES': ('https://github.com/coin-or/qpOASES.git', 'QPOASES_REF', 'CMakeLists.txt'),
    'eiquadprog': ('https://github.com/stack-of-tasks/eiquadprog.git', 'EIQUADPROG_REF', 'src/eiquadprog-fast.cpp'),
    'jrl-cmakemodules': ('https://github.com/jrl-umi3218/jrl-cmakemodules.git', 'JRL_CMAKEMODULES_REF', 'base.cmake'),
}


class NativeBuildPublication(unittest.TestCase):
    def setUp(self):
        self.temp = tempfile.TemporaryDirectory()
        self.root = pathlib.Path(self.temp.name)
        self.native = self.root / 'native'
        self.upstreams = self.root / 'upstream'
        self.upstreams.mkdir()
        self.env = os.environ.copy()
        self.env.update(CPP_ROOT=str(self.native), PYTHON=sys.executable,
                        QPBENCH_REQUIRE_LOCK='1', GIT_CONFIG_COUNT=str(len(DEPENDENCIES)))
        for index, (name, (url, variable, filename)) in enumerate(DEPENDENCIES.items()):
            path = self.upstreams / name
            self.git('init', '-q', str(path))
            source = path / filename
            source.parent.mkdir(parents=True, exist_ok=True)
            source.write_text('fixture source\n')
            self.commit(path, 'initial fixture')
            self.env[variable] = self.git('-C', str(path), 'rev-parse', 'HEAD').strip()
            self.env[f'GIT_CONFIG_KEY_{index}'] = f'url.{path}.insteadOf'
            self.env[f'GIT_CONFIG_VALUE_{index}'] = url
        cmake = self.root / 'fake_cmake'
        cmake.write_text('#!' + sys.executable + '\n' + '''import json,os,pathlib,sys
a=sys.argv[1:]
if a==['--version']:
    print('CMake publication fixture'); raise SystemExit(0)
if '-S' in a:
    build=pathlib.Path(a[a.index('-B')+1]); build.mkdir(parents=True)
    prefix=next(x.split('=',1)[1] for x in a if x.startswith('-DCMAKE_INSTALL_PREFIX='))
    (build/'CMakeCache.txt').write_text('fixture cache\\n')
    (build/'fixture_prefix').write_text(prefix)
elif a[0]=='--build':
    raise SystemExit(23 if os.getenv('INJECT_CMAKE_FAILURE') else 0)
elif a[0]=='--install':
    prefix=pathlib.Path((pathlib.Path(a[1])/'fixture_prefix').read_text())
    (prefix/'lib').mkdir(parents=True, exist_ok=True)
    (prefix/'lib/libqpOASES.a').write_bytes(b'fixture static archive\\n')
    for name in ('qpmad/config.h','eiquadprog/config.hpp'):
        path=prefix/'include'/name; path.parent.mkdir(parents=True,exist_ok=True); path.write_text('fixture config\\n')
else:
    raise SystemExit(99)
''')
        cmake.chmod(0o755)
        self.env['CMAKE'] = str(cmake)

    def tearDown(self):
        self.temp.cleanup()

    def git(self, *args):
        return subprocess.check_output(['git', *args], text=True, stderr=subprocess.DEVNULL)

    def commit(self, path, message):
        self.git('-C', str(path), 'add', '.')
        self.git('-C', str(path), '-c', 'user.name=Regression fixture',
                 '-c', 'user.email=fixture@example.invalid', 'commit', '-qm', message)

    def build(self, success=True, script=None):
        result = subprocess.run(['bash', str(script or HERE/'build_deps.sh')], env=self.env,
                                stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True)
        if success:
            self.assertEqual(result.returncode, 0, result.stdout)
        else:
            self.assertNotEqual(result.returncode, 0, result.stdout)
        return result

    def manifest(self):
        return (self.native/'versions.txt').read_bytes()

    def test_cached_build_records_all_dependencies_and_applies_changed_ref(self):
        self.build()
        first = self.manifest()
        self.assertEqual(len(first.splitlines()), len(DEPENDENCIES))
        self.build()
        self.assertEqual(self.manifest(), first)
        upstream = self.upstreams / 'qpmad'
        (upstream/'release.txt').write_text('next revision\n')
        self.commit(upstream, 'second fixture revision')
        new = self.git('-C', str(upstream), 'rev-parse', 'HEAD').strip()
        self.env['QPMAD_REF'] = new
        self.build()
        self.assertEqual(self.git('-C', str(self.native/'src/qpmad'), 'rev-parse', 'HEAD').strip(), new)
        self.assertIn(('qpmad '+new).encode(), self.manifest())
        self.assertEqual(len(self.manifest().splitlines()), len(DEPENDENCIES))
        self.assertFalse((self.native/'build_incomplete').exists())

    def test_cmake_failure_preserves_previous_manifest_and_library(self):
        self.build()
        previous = self.manifest()
        library = (self.native/'install/lib/libqpOASES.a').read_bytes()
        self.env['INJECT_CMAKE_FAILURE'] = '1'
        result = self.build(success=False)
        self.assertEqual(result.returncode, 23)
        self.assertEqual(self.manifest(), previous)
        self.assertEqual((self.native/'install/lib/libqpOASES.a').read_bytes(), library)
        self.assertTrue((self.native/'build_incomplete').exists())
        self.assertFalse((self.native/'.build_lock').exists())

    def test_unknown_ref_preserves_previous_manifest(self):
        self.build()
        previous = self.manifest()
        self.env['QPMAD_REF'] = 'f' * 40
        self.build(success=False)
        self.assertEqual(self.manifest(), previous)
        self.assertTrue((self.native/'build_incomplete').exists())

    def test_dirty_dependency_is_not_reset(self):
        self.build()
        previous = self.manifest()
        source = self.native/'src/qpmad/include/qpmad/solver.h'
        source.write_text('local edit that must survive\n')
        self.build(success=False)
        self.assertEqual(source.read_text(), 'local edit that must survive\n')
        self.assertEqual(self.manifest(), previous)

    def test_lock_is_not_automatically_removed(self):
        self.build()
        previous = self.manifest()
        (self.native/'.build_lock').mkdir()
        self.build(success=False)
        self.assertTrue((self.native/'.build_lock').exists())
        self.assertEqual(self.manifest(), previous)

    def test_failed_compile_keeps_published_binary_and_marks_it_unusable(self):
        self.build()
        compiler = self.root/'fake_cxx'
        compiler.write_text('#!'+sys.executable+'\n'+'''import os,pathlib,sys
if sys.argv[1:]==['--version']:
    print('C++ publication fixture'); raise SystemExit(0)
if os.getenv('INJECT_CXX_FAILURE'): raise SystemExit(29)
out=pathlib.Path(sys.argv[sys.argv.index('-o')+1]); out.write_bytes(b'fixture executable\\n'); out.chmod(0o755)
''')
        compiler.chmod(0o755)
        self.env['CXX'] = str(compiler)
        receipt = self.root/'build_receipt.json'
        self.env['QPBENCH_NATIVE_BUILD_RECEIPT'] = str(receipt)
        # Freeze the harness fixture against edits by another active developer.
        scripts = self.root/'scripts'
        scripts.mkdir()
        for filename in ('build_cpp_bench.sh', 'cpp_bench.cpp', 'native_measurement.inc', 'repro_native_stats.hpp'):
            shutil.copyfile(HERE/filename, scripts/filename)
        self.build(script=scripts/'build_cpp_bench.sh')
        before = (self.native/'cpp_bench').read_bytes()
        metadata = (self.native/'binary_manifest.json').read_bytes()
        provenance = json.loads(metadata)
        self.assertEqual(provenance['schema'], 2)
        self.assertEqual(provenance['dependency_generation'], str((self.native/'current').resolve()))
        self.assertEqual(json.loads(receipt.read_text())['binary_generation'],
                         str((self.native/'binary_current').resolve()))
        self.assertTrue(any('/source/' in path for path in provenance['inputs']))
        self.env['INJECT_CXX_FAILURE'] = '1'
        result = self.build(success=False, script=scripts/'build_cpp_bench.sh')
        self.assertEqual(result.returncode, 29)
        self.assertEqual((self.native/'cpp_bench').read_bytes(), before)
        self.assertEqual((self.native/'binary_manifest.json').read_bytes(), metadata)
        self.assertTrue((self.native/'binary_build_incomplete').exists())


if __name__ == '__main__':
    unittest.main()
