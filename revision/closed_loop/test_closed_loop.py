"""Deterministic checks for the SRBD feedback experiment. No timing data."""
import unittest

import clarabel
import numpy as np
import scipy.sparse as sp

import problems
from .audit import C, H, Q, independent_model, local_analysis, step, validate
from .model import (DESIRED, DT, HORIZON, HOVER, MPC, PHASES, STEPS, force_series,
                    perturbations, rollout, schedule)


class TestFeedback(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.controller = MPC()
        cls.A, cls.B = independent_model()

    def test_force_and_moment_balance(self):
        self.assertGreater(float(np.min(H-C @ HOVER)), 0.)
        np.testing.assert_allclose(step(DESIRED, HOVER, np.zeros(3)), DESIRED, atol=1.e-12)
        # Each push changes rates, while Euler positions remain unchanged that step.
        impacts = np.array([step(DESIRED, HOVER, f)-DESIRED for f in force_series()])
        np.testing.assert_allclose(impacts, perturbations(), atol=1.e-12)
        self.assertEqual(int(np.count_nonzero(np.linalg.norm(impacts, axis=1) > 1.e-12)), 16)
        self.assertLessEqual(float(np.linalg.norm(force_series(), axis=1).max()), 16.)
        self.assertGreater(impacts[12, 7], 0.)
        self.assertGreater(impacts[43, 6], 0.)

    def test_masks_include_straddling_bursts(self):
        for kind, n in PHASES.items():
            masks = np.stack([schedule(kind, phase) for phase in range(n)])
            expected = 12 if kind in ('isolated', 'burst', 'buffer') else 0
            np.testing.assert_array_equal(masks.sum(axis=1), np.full(n, expected))
            np.testing.assert_array_equal(masks.sum(axis=0), np.full(STEPS, expected*n//STEPS))
        np.testing.assert_array_equal(np.flatnonzero(schedule('burst', 29)),
                                      [0, 1, 29, 30, 31, 59, 60, 61, 89, 90, 91, 119])

    def test_deadline_and_drop_semantics(self):
        for kind in PHASES:
            phase = 13 % PHASES[kind]
            d = rollout(self.controller, kind, phase)
            validate(kind, phase, d, self.A, self.B)
            cmd, u = d['command'], d['plan']
            if kind in ('late', 'predict'):
                np.testing.assert_array_equal(cmd[0], HOVER)
                np.testing.assert_array_equal(cmd[1:], u[:-1, 0])
                e = d['state'][1:] - d['start']
                if kind == 'predict':
                    np.testing.assert_allclose(e, perturbations()[:len(cmd)], atol=1.e-12)
            elif kind == 'burst':
                np.testing.assert_array_equal(cmd[13:16], np.tile(u[12, 0], (3, 1)))
            elif kind == 'buffer':
                np.testing.assert_array_equal(cmd[13:16], u[12, 1:4])
            elif kind == 'isolated':
                np.testing.assert_array_equal(cmd[13], u[12, 0])
            else:
                np.testing.assert_array_equal(cmd, u[:, 0])

    def test_equilibrium_and_local_derivative(self):
        info = local_analysis(self.A, self.B, self.controller)
        self.assertGreater(info['min_equilibrium_slack_N'], 1.e-6)
        x = np.array(info['equilibrium'])
        plan, multiplier = self.controller.solve(x)
        self.assertEqual(float(np.max(np.abs(multiplier))), 0.)
        np.testing.assert_allclose(step(x, plan[0], np.zeros(3)), x, atol=1.e-9)
        # Central differences for each of the 12 physical state coordinates.
        h = 1.e-6
        slopes = []
        for dx in h*np.eye(13)[:12]:
            a, _ = self.controller.solve(x+dx)
            b, _ = self.controller.solve(x-dx)
            slopes.append((a[0]-b[0])/(2*h))
        np.testing.assert_allclose(np.array(slopes).T, self.controller.K[:12, :12],
                                   rtol=1.e-8, atol=1.e-6)

    def test_sparse_clarabel_crosscheck(self):
        # Solve a second formulation at each active candidate and one interior
        # point on each policy. Clarabel independently optimizes the sparse OCP.
        d = problems.srbd_mpc(horizon=HORIZON, dt=DT, form='sparse')
        q = np.r_[np.tile(-Q @ DESIRED, HORIZON), np.zeros(12*HORIZON)]
        Z = sp.vstack([d['A'], d['G']], format='csc')
        P = sp.triu(d['P'], format='csc')
        cones = [clarabel.ZeroConeT(13*HORIZON), clarabel.NonnegativeConeT(24*HORIZON)]
        settings = clarabel.DefaultSettings()
        settings.verbose = False
        settings.max_threads = 1
        settings.tol_gap_abs = settings.tol_gap_rel = settings.tol_feas = 1.e-11
        checked = 0
        for kind, count in PHASES.items():
            for phase in range(count):
                data = rollout(self.controller, kind, phase)
                excess = np.max(data['plan'] @ C.T - H, axis=(1,2))
                selected = set(np.flatnonzero(excess >= -1.e-6))
                checked += len(selected)
                if phase == 0:
                    self.assertLess(excess[16], -1.e-6)
                    selected.add(16)
                for t in sorted(selected):
                    rhs = np.r_[self.A @ data['start'][t], np.zeros(13*(HORIZON-1)), d['h']]
                    result = clarabel.DefaultSolver(P, q, Z, rhs, cones, settings).solve()
                    self.assertEqual(result.status, clarabel.SolverStatus.Solved)
                    u = np.asarray(result.x)[13*HORIZON:]
                    np.testing.assert_allclose(u, data['plan'][t].ravel(), rtol=0, atol=1.e-4,
                                               err_msg=f'{kind} phase {phase} step {t}')
        self.assertGreater(checked, 0)

    def test_corrupt_records_rejected(self):
        data = rollout(self.controller, 'burst', 13)
        # The plan at t=13 was never delivered. It must still pass the KKT audit.
        for key, index in [('planned_losses', (13,)), ('state', (17, 2)), ('start', (10, 4)),
                           ('command', (22, 0)), ('plan', (13, 9, 5)), ('multiplier', (13, 3, 2))]:
            broken = {**data, key: data[key].copy()}
            if key == 'planned_losses':
                broken[key][index] = False
            else:
                broken[key][index] += .05
            with self.subTest(key=key), self.assertRaises(ValueError):
                validate('burst', 13, broken, self.A, self.B)


if __name__ == '__main__':
    unittest.main()
