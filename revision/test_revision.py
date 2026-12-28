"""Deterministic regression checks. No service times are collected here."""
from pathlib import Path
import tempfile
import unittest
import numpy as np
import problems
from revision import audit_qps as aq
from revision import check_guard as guard
from revision import mixed
from revision.cuda.__main__ import inputs,packed
from revision.cuda.audit import kkt

class Qualification(unittest.TestCase):
    def setUp(self):
        self.r=dict(cores_busy=.3,cpu_busy=.05,sibling_busy=.01,ac=1,throttle_ms=0,
                    external_gpu=0,temp_mC=65000)
    def test_quiet_rules(self):
        self.assertTrue(guard.valid(self.r,True))
        for s,v in [('cores_busy',.8),('cpu_busy',.12),('sibling_busy',.12),('temp_mC',80000)]:
            self.assertFalse(guard.valid(dict(self.r,**{s:v}),True),s)
    def test_eligibility(self):
        self.assertTrue(guard.valid(dict(self.r,cpu_busy=1,cores_busy=1.1),False))
        for s,v in [('ac',0),('cores_busy',1.1),('throttle_ms',1),('external_gpu',1),
                    ('sibling_busy',.25),('temp_mC',90000),('temp_mC',0)]:
            self.assertFalse(guard.valid(dict(self.r,**{s:v}),False),s)
    def test_malformed_pointer(self):
        with tempfile.TemporaryDirectory() as p:
            r=Path(p)
            (r/'accepted.txt').write_text('../elsewhere')
            with self.assertRaises(ValueError):
                guard.verify(r)

class Optimization(unittest.TestCase):
    def test_exact_kkt_and_primal(self):
        p=dict(P=np.eye(2),q=np.array([-2.,-2.]),A=np.array([[0.,1.]]),b=np.array([1.]),
               G=np.array([[1.,0.],[-1.,0.]]),h=np.array([.5,0.]))
        ref=aq.kkt_reference(p)
        np.testing.assert_allclose(ref['x'],[.5,1])
        np.testing.assert_allclose(ref['z'],[1.5,0])
        self.assertEqual(ref['active'],[0])
        self.assertEqual(aq.primal(p,np.array([.75,1.])),.25)
    def test_shift_changes_normalized_cost(self):
        p=aq.dense(problems.wbc_id(seed=0))
        ref=p['ref']=aq.kkt_reference(p)
        x=np.asarray(ref['x'])
        self.assertTrue(aq.assessment(p,x)['eligible'])
        e=aq.assessment(p,x+np.eye(len(x))[0]*.01)
        self.assertNotEqual(e['distance'],e['shifted'])
        self.assertFalse(e['eligible'])
    def test_farkas_ray(self):
        p=aq.dense(problems.wbc_id(seed=0,infeasible=True))
        z=np.zeros(len(p['h']))
        z[4]=z[-1]=1
        self.assertEqual(z@p['h'],-50.)
        self.assertEqual(aq.norm(p['G'].T@z),0.)
    def test_safe_vector(self):
        self.assertIsNone(aq.safe_vector(None,3))
        self.assertIsNone(aq.safe_vector([1,2],3))
        self.assertIsNone(aq.safe_vector([0,np.inf,np.nan],3))
        np.testing.assert_array_equal(aq.safe_vector([[2.]],1),[2.])
    def test_metric_projection(self):
        p=aq.dense(problems.wbc_id(seed=0))
        d=inputs(p,13,4)
        np.testing.assert_array_equal(d['qs'][4],p['q'])
        self.assertEqual(len(packed(d)),26832+17*240+23808)
        for q in d['qs'][::4]:
            x0=d['M']@q+d['offset']
            np.testing.assert_allclose(p['A']@x0,p['b'],rtol=1e-9,atol=1e-9)
            np.testing.assert_allclose(d['E'].T@(p['P']@x0+q),0.,atol=1e-9)
    def test_multipliers_and_defect(self):
        d=aq.dense(problems.wbc_id(seed=0))
        r=aq.kkt_reference(d)
        x=np.array([r['x']])
        self.assertLess(kkt(d,d['q'][None,:],x).max(),1e-9)
        self.assertGreater(kkt(d,d['q'][None,:],x+.01).max(),1e-3)
        with self.assertRaises(ValueError):
            inputs(aq.dense(problems.wbc_id(seed=0,infeasible=True)),1,1)
    def test_schedule(self):
        from collections import Counter
        data=list(mixed.schedule())
        self.assertEqual(len(data),40400)
        self.assertEqual(data,list(mixed.schedule()))
        self.assertEqual(Counter((s,n) for t,n,s in data if t>=0),
            {(s,n):400 if n==mixed.FAULT else 1200 for s in mixed.SOLVERS
             for n in (*mixed.NAMES,mixed.FAULT)})
        for j in range(0,len(data),4):
            self.assertEqual(len({(i,n) for i,n,s in data[j:j+4]}),1)
            self.assertEqual(len({s for i,n,s in data[j:j+4]}),4)

if __name__=='__main__':
    unittest.main()
