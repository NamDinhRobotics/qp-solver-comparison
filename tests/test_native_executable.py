"""Run the compiled native harness against analytic and infeasible QPs.

Set QPBENCH_NATIVE_BINARY to the executable produced by build_cpp_bench.sh.
These tests execute all three native solvers (six configurations); no saved
benchmark measurement is changed or used as the numerical oracle.
"""
import json
import math
import os
from pathlib import Path
import subprocess
import tempfile
import unittest

BINARY=os.environ.get('QPBENCH_NATIVE_BINARY')


def write_problem(path,infeasible=False):
    # min x0^2+2*x1^2-2*x0-8*x1, x>=0, x0+x1<=2.
    # KKT optimum (1/3,5/3), f=-25/3, active multiplier=4/3.
    if infeasible:
        G='1 0 -1 0';h='0 -1';ni=2
    else:
        G='-1 0 0 -1 1 1';h='0 0 2';ni=3
    path.write_text(f'2 0 {ni}\n2 0 0 4\n-2 -8\n{G}\n{h}\n')


@unittest.skipUnless(BINARY and Path(BINARY).is_file(),'set QPBENCH_NATIVE_BINARY after native build')
class NativeExecutable(unittest.TestCase):
    def run_harness(self,path,reps='2'):
        env=os.environ.copy();env['QPBENCH_NATIVE_WARMUP']='1'
        return subprocess.run([BINARY,reps,str(path)],env=env,text=True,capture_output=True,timeout=30)

    def test_analytic_qp_all_native_configurations_and_json_escaping(self):
        with tempfile.TemporaryDirectory() as d:
            path=Path(d)/'analytic"qp.txt';write_problem(path)
            process=self.run_harness(path)
            self.assertEqual(process.returncode,0,process.stderr)
            data=json.loads(process.stdout)
        self.assertEqual(len(data),6)
        self.assertEqual({r['solver'] for r in data},{'qpmad','eiquadprog','qpOASES','qpOASES_hotstart','qpOASES_mpc','qpOASES_mpc_hotstart'})
        for row in data:
            with self.subTest(solver=row['solver']):
                self.assertEqual(row['instance'],'analytic"qp')
                self.assertEqual(row['n_ok'],2);self.assertEqual(row['warmup_failed'],0)
                self.assertEqual(row['status'],'ok');self.assertEqual(len(row['warmup']),1)
                self.assertEqual(len(row['attempts']),2)
                self.assertAlmostEqual(row['median_ms'],sum(a['ms'] for a in row['attempts'])/2,places=12)
                for i,a in enumerate(row['attempts']):
                    self.assertIn('solver_status',a)
                    self.assertLess(a['rel_violation'],1e-7)
                    expected=-25./3.
                    if 'hotstart' in row['solver']:
                        r=i+1  # one excluded warmup precedes measured r=1,2
                        g=[-2*(1+1e-3*math.sin(.1*r)),-8*(1+1e-3*math.sin(.1*r+1))]
                        multiplier=(-g[0]/2-g[1]/4-2)/.75
                        x=[(-g[0]-multiplier)/2,(-g[1]-multiplier)/4]
                        expected=x[0]**2+2*x[1]**2+g[0]*x[0]+g[1]*x[1]
                        legacy=x[0]**2+2*x[1]**2-2*x[0]-8*x[1]
                        self.assertGreater(abs(expected-legacy),1e-4)
                    self.assertAlmostEqual(a['objective'],expected,places=7)

    def test_all_failure_has_null_summary_and_no_stale_objective(self):
        with tempfile.TemporaryDirectory() as d:
            path=Path(d)/'infeasible.txt';write_problem(path,infeasible=True)
            process=self.run_harness(path)
            self.assertEqual(process.returncode,0,process.stderr)
            data=json.loads(process.stdout)
        for row in data:
            with self.subTest(solver=row['solver']):
                self.assertEqual(row['n_ok'],0)
                self.assertIsNone(row['median_ms']);self.assertIsNone(row['objective'])
                self.assertGreater(row['warmup_failed'],0)
                self.assertEqual(row['n_attempted']+row['n_unattempted'],2)
                for attempt in row['attempts']:
                    self.assertFalse(attempt['ok']);self.assertIsNone(attempt['objective'])

    def test_rejects_invalid_repetitions_and_malformed_input_before_json(self):
        with tempfile.TemporaryDirectory() as d:
            path=Path(d)/'tiny.txt';write_problem(path)
            process=self.run_harness(path,reps='2garbage')
            self.assertNotEqual(process.returncode,0);self.assertEqual(process.stdout,'')
            path.write_text('1 0 1\nnan\n-1\n-1\n0\n')
            process=self.run_harness(path)
            self.assertNotEqual(process.returncode,0);self.assertEqual(process.stdout,'')


if __name__=='__main__':unittest.main()
