"""Solver-free protocol tests and an optional numerical check of the synthetic QP."""
import unittest
import numpy as np
from .analyze import stats
from .protocol import CASES, POSES, SUPPORT, score


class Checks(unittest.TestCase):
    def test_switches(self):
        self.assertEqual(len(POSES),4)
        self.assertEqual(len({s for seq in CASES.values() for s in seq}),31)
        self.assertEqual([len(c) for c in SUPPORT],[4,3,2,3,4,3,2,3,4])
        for a,b in zip(SUPPORT,SUPPORT[1:]):
            self.assertEqual(len(set(a)^set(b)),1)
        self.assertEqual({c for c in SUPPORT if len(c)==2},{'03','12'})

    def test_quality_excludes_failed_fit_and_records_force_deviation(self):
        # Analytic unconstrained minimum at zero with 2 contact force triplets.
        d=dict(P=np.eye(24),q=np.zeros(24),G=np.zeros((36,24)),h=np.ones(36),
               A=np.eye(24)[:12],b=np.zeros(12))
        ref=dict(x=np.zeros(24),objective=0.)
        x=np.zeros(24)
        self.assertTrue(score(d,x,ref)['quality_pass'])
        x[20]=2.
        error=score(d,x,ref)
        self.assertFalse(error['quality_pass'])
        self.assertEqual(error['force_linf_N'],2.)
        self.assertEqual(error['normal_sum_N'],2.)

    def test_missing_blocks_ranking(self):
        result=stats([dict(index=0,status='not_available',ms=None)])
        self.assertIsNone(result['median_ms'])
        self.assertFalse(result['eligible'])

    def test_synthetic_reference(self):
        try:
            import clarabel
        except ImportError:
            self.skipTest('requires Clarabel')
        import problems
        from .model import witness
        from .protocol import FIELDS
        d=problems.wbc_id(seed=0)
        data={k:d.get(k+'_dense',d[k]) for k in FIELDS}
        r=witness(data)
        self.assertLess(max(r['kkt'].values()),1e-8)
        self.assertEqual(len(r['active']),12)
        self.assertAlmostEqual(r['total_normal_N'],21.7201952,places=6)

if __name__=='__main__':
    unittest.main()
