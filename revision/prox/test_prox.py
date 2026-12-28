"""Algebraic regression tests. No external QP solver or timing required."""
import itertools
from pathlib import Path
import sys
import unittest

sys.dont_write_bytecode = True
sys.path.insert(0, str(Path(__file__).resolve().parent))

import numpy as np
from cases import design, prepare_case, witness
from first_step import newton, friction_relations
from prepare import replace_once
from scalar import prediction, H, MU, RHO
from verify import compare_summaries


class InfeasibilityTests(unittest.TestCase):
    def test_plan_is_complete(self):
        rows = list(design())
        self.assertEqual(len(rows), 36)
        self.assertEqual(len({tuple(sorted(r.items())) for r in rows}), 36)
        self.assertEqual(sum(p["control"] for p in rows), 4)
        self.assertEqual(sum(p["finite"] for p in rows), 12)
        self.assertEqual(sum(not p["ruiz"] for p in rows), 4)

    def test_strict_margin_and_bounds(self):
        C = np.array([[1., 0., -.6], [-1., 0., -.6], [0., 1., -.6], [0., -1., -.6],
                      [0., 0., 1.], [0., 0., -1.]])
        u = np.array([0., 0., 0., 0., 250., -5.])
        data = dict(C=C, u=u)
        for profile in design():
            B, h, lo = prepare_case(data, profile)
            if profile["control"]:
                self.assertLess(h[4], -h[5])
                continue
            x = witness(1)[:3]
            self.assertGreater(float((h-B@x).min()), 0.)
            for sx, sy, z in itertools.product((-1., 1.), (-1., 1.), (5., 250.)):
                v = np.array([.6 * sx * z, .6 * sy * z, z])
                self.assertLessEqual(float((B@v-h).max()), 1.e-10)
                if lo is not None:
                    self.assertGreater(float((B@v-lo).min()), 0.)
        w = witness(40)
        bound = min(u - C@w[:3]) - np.linalg.norm(w, 1) * 1e-4
        self.assertAlmostEqual(bound, 17.18712)

    def test_scalar_newton_system(self):
        p = prediction()
        K = np.array([[H + RHO, 1., 1.], [1., -MU, 0.], [1., 0., -MU]])
        dx, z1, z2 = np.linalg.solve(K, np.array([0., -1., -2.]))
        np.testing.assert_allclose([dx, z1, z2], [p["dx"], *p["dz"]])
        z = np.array([z1, z2])
        support = max(float(z @ corner) for corner in
                      itertools.product((-3., -1.), (-3., -2.)))
        self.assertAlmostEqual(support, p["box_support"])
        self.assertGreater(support, 0.)
        cutoff = 1.e-4 * np.linalg.norm(z, np.inf)
        self.assertLessEqual(p["norm_residual"], cutoff)
        self.assertLessEqual(p["shipped_scalar"], -cutoff)
        self.assertGreater(p["norm_ratio"], 1.e-6)
        self.assertLess(p["norm_ratio"], 1.e-4)

    def test_guarded_patch(self):
        self.assertEqual(replace_once("abc", "b", "B"), "aBc")
        with self.assertRaises(ValueError):
            replace_once("abc", "q", "Q")
        with self.assertRaises(ValueError):
            replace_once("abab", "a", "A")

    def test_friction_newton_identity(self):
        # Activate the two y rows and lower normal, with arbitrary row scales.
        C = np.array([[1., 0., -.6], [-1., 0., -.6], [0., 1., -.6], [0., -1., -.6],
                      [0., 0., 1.], [0., 0., -1.]])
        u = np.array([0., 0., 0., 0., 250., -5.])
        h = 1.e-5
        g = -(h+RHO)*np.array([9., .1, -6.])
        for scales in (np.ones(6), np.array([1., .75, .51, 1., .9, .2])):
            x0, s, up, lo, distance = newton(h*np.eye(3), g, scales[:, None]*C,
                                              scales*u, -301.*scales)
            self.assertFalse(lo.any())
            self.assertGreater(distance, 0.)
            records = friction_relations(up, scales, s, x0)
            self.assertEqual(len(records), 1)
            self.assertEqual(records[0]["axis"], "y")
            self.assertLess(records[0]["relation_error"], 1.e-9)
            self.assertAlmostEqual(records[0]["combination"], -60.)

    def test_portable_roundoff_policy(self):
        def summary(err, decision=True):
            return dict(rows=[dict(control=True, backend="dense", eps="default", N=40,
                signed_trigger=dict(test_vector_error_inf=err, dz_inf=7.5e7,
                                    decision=decision))], baseline=[])
        self.assertEqual(len(compare_summaries(summary(6.e-9), summary(1.2e-8))), 1)
        with self.assertRaises(ValueError):
            compare_summaries(summary(6.e-9), summary(1.2e-8, False))
        with self.assertRaises(ValueError):
            compare_summaries(summary(6.e-9), summary(2.e-5))


if __name__ == "__main__":
    unittest.main()
