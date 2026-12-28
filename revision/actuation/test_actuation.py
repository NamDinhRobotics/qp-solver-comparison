"""Small algebraic checks. No standing-grid collection or solver calls."""
import unittest
import numpy as np

from . import __main__ as report
from .model import (DT, DESIRED, PLANTS, analytic, reference, augmented, controller,
                    fixed_point, acceleration)
from revision.closed_loop.audit import independent_model


class TestActuation(unittest.TestCase):
    def test_one_third_tick(self):
        A,B = independent_model()
        for kind in PLANTS:
            for d in (0.,DT/3.,DT):
                parts = analytic(kind,d)
                exact = reference(kind,d,A,B)
                for a,b in zip(parts,exact,strict=True):
                    np.testing.assert_allclose(a,b,atol=1.e-14,rtol=0.)
                _,old,new,_ = parts
                np.testing.assert_allclose(old+new,analytic(kind,0.)[2],atol=1.e-14)
        with self.assertRaises(ValueError):
            analytic('zoh',DT+.01)

    def test_sequential_constant_accelerations(self):
        # A direct two-interval propagation also fixes the old/new convention.
        x = np.arange(12)/100.
        old = np.arange(12,dtype=float)
        new = old[::-1]
        d = .4*DT
        q,v = x[:6].copy(), x[6:].copy()
        for u,t in ((old,d),(new,DT-d)):
            a = acceleration() @ u
            a[5] += DESIRED[12]
            q += v*t+.5*a*t*t
            v += a*t
        F,O,N,g = analytic('zoh',d)
        np.testing.assert_allclose(F @ x+O @ old+N @ new+g,np.r_[q,v],atol=1.e-14)

    def test_uncompensated_endpoints(self):
        law = np.column_stack((.03*np.eye(12),np.arange(12)))
        for mode in PLANTS:
            F,_,B,g = analytic(mode,0.)
            first,c = augmented(analytic(mode,0.),law)
            last,b = augmented(analytic(mode,DT),law)
            self.assertEqual(first.shape,(24,24))
            np.testing.assert_allclose(first[:12,:12],F+B @ law[:,:12])
            np.testing.assert_array_equal(first[:12,12:],np.zeros((12,12)))
            np.testing.assert_allclose(c[:12],g+B @ law[:,12])
            np.testing.assert_allclose(last[:12],np.hstack((F,B)))
            np.testing.assert_allclose(b[:12],g)
            np.testing.assert_array_equal(first[12:],last[12:])
        with self.assertRaises(ValueError):
            augmented(analytic('euler',0.),law[:,:12])

    def test_tiny_lifted_problem_and_steady_state(self):
        # This short horizon is deliberately outside the reported sweep.
        blocks,law,checks = controller(3)
        self.assertLess(checks['max_gain_or_offset_error'],1.e-8)
        for mode in PLANTS:
            point,record = fixed_point(mode,blocks,law)
            self.assertGreater(record['min_slack_N'],0.)
            M,b = augmented(analytic(mode,.35*DT),law)
            np.testing.assert_allclose(M @ point+b,point,atol=1.e-9,rtol=0.)

    def test_multiple_crossings_and_tangency(self):
        def sample(t):
            return dict(delay_ms=t,rho=1.+(t-.31)*(t-1.21))
        brackets = report.crossings([sample(float(i)) for i in range(3)],sample)
        self.assertEqual([p['direction'] for p in brackets],['down','up'])
        for target,row in zip((.31,1.21),brackets,strict=True):
            lo,hi = row['left']['delay_ms'],row['right']['delay_ms']
            self.assertLessEqual(lo,target)
            self.assertGreaterEqual(hi,target)
            self.assertLessEqual(hi-lo,report.WIDTH_MS)
        tangent = [dict(delay_ms=i,rho=1.+(i-1.)**2) for i in range(3)]
        self.assertEqual(report.crossings(tangent,sample),[])


if __name__ == '__main__':
    unittest.main()
