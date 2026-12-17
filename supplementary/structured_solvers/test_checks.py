"""Numerical and integrity tests. Never perform timing here."""
from pathlib import Path
import tempfile
import unittest

import numpy as np
import problems
from .adapters import stages
from .analyze import load, summarize
from .validate import check, digest, reference


class StructuredTests(unittest.TestCase):
    def test_stage_equivalence(self):
        rng = np.random.default_rng(12)
        for n in [10,20,30,40]:
            p = problems.srbd_mpc(n)
            data = stages(p,n)
            self.assertEqual(len(data),n+1)
            x = rng.normal(size=13*n)
            u = rng.normal(size=12*n)
            z = np.r_[x,u]
            eq, ineq = [], []
            cost = 0.
            for k,t in enumerate(data):
                if k:
                    prev = x[13*(k-1):13*k]
                    cost += (0.5*(t['Q']@prev)+t['q'])@prev
                if k<n:
                    ui = u[12*k:12*(k+1)]
                    eq.extend(x[13*k:13*(k+1)]-t['b']-t['B']@ui-(t['A']@prev if k else 0.))
                    ineq.extend(t['D']@ui-t['ug'])
                    self.assertFalse(np.any(t['lg_mask']))
                    self.assertTrue(np.all(t['ug_mask']))
                    cost += (0.5*(t['R']@ui)+t['r'])@ui
            self.assertAlmostEqual(cost, (0.5*(p['P']@z)+p['q'])@z)
            np.testing.assert_allclose(eq,p['A']@z-p['b'],atol=1e-13)
            np.testing.assert_allclose(ineq,p['G']@z-p['h'],atol=1e-13)

    def test_unmodelled_terms_rejected(self):
        p = problems.srbd_mpc(10)
        before = digest(p)
        p['P'] = p['P'].tolil()
        p['P'][0,13] = 0.5
        p['P'] = p['P'].tocsc()
        self.assertNotEqual(digest(p),before)
        with self.assertRaises(ValueError):
            stages(p,10)

    def test_references(self):
        for n in [0,10,20,30,40]:
            for s in range(5):
                p = problems.srbd_mpc(n,seed=s) if n else problems.wbc_id(seed=s)
                x,info = reference(p)
                self.assertLess(max(info['kkt'].values()),1e-8)
                self.assertTrue(check(p,x,x,n)['passed'])
                self.assertFalse(check(p,np.zeros_like(x),x,n)['passed'])
                with self.assertRaises(ValueError):
                    check(p,x[:-1],x,n)

    def test_incomplete_runs_rejected(self):
        with self.assertRaises(ValueError):
            summarize([])
        with tempfile.TemporaryDirectory() as tmp:
            (Path(tmp)/'records.json').write_text('{"run": 2}')
            with self.assertRaises(ValueError):
                load(tmp,0)


if __name__=='__main__':
    unittest.main()
