import math, pathlib, sys, types, unittest
from unittest.mock import patch
import numpy as np
sys.path.insert(0,str(pathlib.Path(__file__).resolve().parents[1]))
import repro_measurement as r
import repro_pipeline as pipe

class Measurement(unittest.TestCase):
    def setUp(self):
        self.p=types.SimpleNamespace(P=np.eye(1),q=np.array([-2.]),G=np.array([[-1.]]),h=np.array([0.]),A=None,b=None)
        self.ok=types.SimpleNamespace(found=True,x=np.array([2.]))
        self.fail=types.SimpleNamespace(found=False,x=None)
    def test_legacy_last_success_bug(self):
        seq=[self.fail]*99+[self.ok]
        legacy_found=seq[-1].found
        got,_=r.measure(self.p,lambda p:seq.pop(0),100,warmup=0)
        self.assertTrue(legacy_found);self.assertEqual(got['n_ok'],1);self.assertEqual(got['n_failed'],99)
        self.assertEqual(got['status'],'partial_failure');self.assertNotIn('median_ms',got)
        self.assertEqual(got['success_latency']['n'],1);self.assertEqual(got['failed_latency']['n'],99)
    def test_nan_invalid(self):
        got,_=r.measure(self.p,lambda p:types.SimpleNamespace(found=True,x=[float('nan')]),2,0)
        self.assertEqual(got['n_ok'],0);self.assertEqual(got['attempts'][0]['status'],'invalid')
    def test_exception_retained(self):
        def fail(p): raise RuntimeError('test injected failure')
        got,_=r.measure(self.p,fail,2,0)
        self.assertEqual(got['status'],'error');self.assertIn('injected',got['attempts'][0]['error'])
    def test_warmup_failure(self):
        seq=[self.fail,self.ok];got,_=r.measure(self.p,lambda p:seq.pop(0),1,1)
        self.assertEqual(got['warmup_failed'],1);self.assertFalse(got['found'])
    def test_success(self):
        got,_=r.measure(self.p,lambda p:self.ok,3,1)
        self.assertEqual(got['status'],'ok');self.assertEqual(got['n_ok'],3);self.assertEqual(got['attempts'][0]['objective'],-2.)
    def test_finite_infeasible_separate(self):
        s=types.SimpleNamespace(found=True,x=np.array([-1.]))
        got,_=r.measure(self.p,lambda p:s,1,0)
        self.assertEqual(got['status'],'ok');self.assertEqual(got['rel_ineq_violation'],1.)
    def test_wrong_shape(self): self.assertFalse(r.finite_solution([1.,2.],1))
    def test_perturbed_objective(self):
        x=np.array([2.]);q=np.array([-1.5]);f=r.native_primal(self.p.P,q,self.p.G,self.p.h,x,True,'stub')
        self.assertEqual(f,-1.);self.assertNotEqual(f,r.check(self.p,self.ok)['objective'])
    def test_native_bad_status(self):
        with self.assertRaises(ValueError):r.native_primal(self.p.P,self.p.q,self.p.G,self.p.h,self.ok.x,False,'stub')
    def test_median_even(self):self.assertEqual(r.latency([1,3])['median_ms'],2)
    def test_reference(self):
        ref,used,_=r.independent_reference({'a':1.,'b':1.,'c':1.},'a');self.assertEqual(ref,1.);self.assertNotIn('a',used)
        self.assertIsNone(r.independent_reference({'a':1.,'b':1.},'a')[0]);self.assertIsNone(r.independent_reference({'a':1.,'b':3.})[0])
    def test_seed_common(self):
        rows=[{'A':{'found':True,'median_ms':1.},'B':{'found':True,'median_ms':2.},'C':{'found':True,'median_ms':.1}}, {'A':{'found':True,'median_ms':1.},'B':{'found':True,'median_ms':2.},'C':{'found':False}}]
        rank=lambda rs:sorted((s for s in rs if rs[s]['found']),key=lambda s:rs[s]['median_ms'])
        got=r.common_seed_summary(rows,rank);self.assertEqual(set(got),{'A','B'});self.assertEqual(got['A']['rank_max'],1)
    def test_missing_version(self):self.assertIsNone(r.version('package-that-cannot-exist-qp-repro-test'))
    def test_run_directory_collision(self):
        import tempfile
        with tempfile.TemporaryDirectory() as d:
            with self.assertRaises(FileExistsError):pipe.run(d)
    def test_nonfinite_json(self):
        import tempfile
        with tempfile.TemporaryDirectory() as d:
            dest=pathlib.Path(d)/'x.json'
            with self.assertRaises(ValueError):pipe.atomic_json(dest,{'bad':float('nan')})
            self.assertFalse(dest.exists())
    def test_stage_failure_manifest(self):
        import tempfile, json, os
        with tempfile.TemporaryDirectory() as tmp:
            root=pathlib.Path(tmp); src=root/'src';src.mkdir(); work=root/'work'
            # Exercise the actual orchestrator with synthetic stage commands.
            (src/'run_bench.py').write_text("import sys,json; json.dump({'env':{'available_solvers':[]}},open(sys.argv[-1],'w'))")
            (src/'build_deps.sh').write_text('exit 7\n')
            (src/'build_cpp_bench.sh').write_text('exit 0\n')
            for n in ('export_problems.py','proxqp_version_check.py','warmstart_controlled.py','matched_tolerance.py','wbc_urdf.py','seed_study.py','gpu_floor.py','make_tables.py','make_figures.py'):
                (src/n).write_text('raise SystemExit(3)\n')
            with patch.object(pipe,'HERE',src), patch.dict(os.environ,{'QPBENCH_CPUS':'','QPBENCH_REQUIRE_LOCK':'0'},clear=False):
                self.assertEqual(pipe.run(work),1)
            man=json.loads((work/'run_manifest.json').read_text())
            self.assertEqual(man['state'],'partial'); self.assertEqual(man['stages']['native_deps']['returncode'],7)
            self.assertEqual(man['stages']['native_build']['state'],'blocked');self.assertEqual(man['stages']['native']['state'],'blocked')
            self.assertEqual(man['stages']['report']['state'],'failed');self.assertFalse((work/'results.json').exists())
            self.assertTrue((work/'results.json.partial').exists())
            self.assertFalse((work/'cpp_results.json').exists())
    def test_scipy_real_tiny_qp(self):
        from scipy.optimize import minimize
        # This is a real QP solved by SLSQP, NOT one of the 14 measured solvers.
        def solve(p):
            v=minimize(lambda x:float(.5*x@p.P@x+p.q@x),np.zeros(1),method='SLSQP',jac=lambda x:p.P@x+p.q,constraints=[{'type':'ineq','fun':lambda x:p.h-p.G@x}])
            return types.SimpleNamespace(found=v.success,x=v.x)
        got,_=r.measure(self.p,solve,3,1)
        self.assertEqual(got['n_ok'],3);self.assertAlmostEqual(got['attempts'][-1]['objective'],-2.,places=8)

if __name__=='__main__':unittest.main()
