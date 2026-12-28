"""Small untimed algebra and accounting tests. No campaign collection."""
import math
from pathlib import Path
import unittest

import numpy as np

from revision.closed_loop import audit
from revision.closed_loop.model import ANGLE_LIMIT, DESIRED, HOVER, MPC
from . import __main__ as report, checks


class InscribedSquare(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.A, cls.B = audit.independent_model()
        cls.ctrl = checks.controller()

    def test_only_the_tangential_coefficients_change(self):
        original = MPC()
        for attr in ('A','B','P','K','c','h'):
            np.testing.assert_array_equal(getattr(original,attr),getattr(self.ctrl,attr))
        mask = original.G != self.ctrl.G
        np.testing.assert_array_equal(mask, original.G == -.6)
        self.assertEqual(int(mask.sum()), 4*4*10)
        self.assertTrue(np.all(self.ctrl.G[mask] == -.6/math.sqrt(2.)))
        self.assertFalse(np.shares_memory(checks.INNER, audit.C))

    def test_corner_and_conservatism(self):
        u = HOVER.copy()
        u[:3] = [3., -3., 5.]
        self.assertAlmostEqual(np.max(audit.C @ u - audit.H), 0., delta=1.e-14)
        self.assertGreater(checks.circle(u).max(), 1.)
        u[:2] /= math.sqrt(2.)
        self.assertAlmostEqual(np.max(checks.INNER @ u - audit.H), 0.)
        self.assertAlmostEqual(checks.circle(u).max(), 0.)
        u[:2] = [2.8,0.]
        self.assertLess(checks.circle(u).max(), 0.)
        self.assertGreater(np.max(checks.INNER @ u - audit.H), 0.)

    def test_active_plan_and_multiplier_corruption(self):
        x = DESIRED.copy()
        x[9] = .7
        u,z = self.ctrl.solve(x)
        self.assertGreater(z.max(), 1.e-7)
        residual = checks.optimality(x[None],u[None],z[None],self.A,self.B)
        self.assertLess(max(residual.values()), audit.TOL)
        bad = checks.optimality(x[None],u[None],-z[None],self.A,self.B)
        self.assertGreater(bad['negative_dual'], audit.TOL)
        self.assertGreater(bad['stationarity'], audit.TOL)

    def test_local_interior(self):
        point = checks.local(self.ctrl,self.A,self.B)
        self.assertGreater(point['min_equilibrium_slack_N'],0.)
        self.assertAlmostEqual(point['radius']['immediate'],point['radius']['predict'])
        self.assertGreater(point['radius']['late'],1.)
        self.assertEqual(set(point['periodic']),{'isolated','burst','buffer'})
        for p in point['periodic'].values():
            self.assertGreater(p['min_slack_N'], 0.)
            self.assertLess(p['closure'], audit.TOL)

    def test_prefix_excludes_crossing_and_reports_paired_difference(self):
        x = np.tile(DESIRED,(3,1))
        y = x.copy()
        y[1,3] = .004
        y[2,0] = ANGLE_LIMIT + .001
        d = report.describe(dict(command=np.tile(HOVER,(2,1)), state=y))
        self.assertEqual(d['exit_transition'], 2)
        self.assertEqual(d['pre_exit'], 1)
        pair = report.compare(x,y,d['pre_exit'])
        self.assertAlmostEqual(pair['inner_minus_outer']['position_mm'],4.)
        self.assertEqual(pair['inner']['attitude_deg'],0.)
        self.assertIsNone(report.spans([{'full':None}],'full'))

    def test_refuses_existing_output(self):
        with self.assertRaisesRegex(ValueError, 'must be new'):
            report.run(Path('.'),Path('.'))


if __name__ == '__main__':
    unittest.main()
