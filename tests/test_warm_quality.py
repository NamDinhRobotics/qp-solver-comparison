"""Functional checks only. No benchmark latency is used as a regression oracle."""
import importlib.util
import itertools
from pathlib import Path
import sys
import types
import unittest
from unittest.mock import patch

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import warmstart_controlled as warm


class WarmReferenceTests(unittest.TestCase):
    def setUp(self):
        # min x²/2 + qx for x <= 1. One interior step and one active bound.
        self.data = (np.eye(1), np.eye(1), np.ones(1), [np.array([0.]), np.array([-2.])])
        self.checks = warm.numerical_reference(*self.data)
        self.ref = [row['objective'] for row in self.checks['steps']]

    def test_independent_reference_interior_and_active(self):
        self.assertEqual(self.checks['strictly_interior_count'], 1)
        self.assertEqual(self.ref, [0., -1.5])
        self.assertEqual(self.checks['steps'][1]['active_rows'], [0])
        self.assertEqual(self.checks['steps'][1]['first_control_N'], [1.])
        for step in self.checks['steps']:
            self.assertLessEqual(max(step['kkt_residuals'].values()), warm.KKT_TOL)

    def test_reference_rejects_indefinite_and_nonfinite_data(self):
        P,G,h,qs = self.data
        with self.assertRaises(np.linalg.LinAlgError):
            warm.numerical_reference(-P,G,h,qs)
        with self.assertRaises(ValueError):
            warm.numerical_reference(P,G,h,[np.array([np.nan])])

    def test_reference_must_align_objectives_and_controls(self):
        with self.assertRaisesRegex(ValueError, 'alignment'):
            warm.osqp_check_termination_probe(*self.data, ref=self.ref[::-1], checks=self.checks)

    def test_only_first_control_is_compared(self):
        n = 2 * warm.NU
        data = (np.eye(n), np.eye(n), np.ones(n), [np.zeros(n)])
        checks = warm.numerical_reference(*data)
        x = np.zeros(n)
        x[warm.NU-1] = -0.75
        x[warm.NU] = -3.
        with patch.object(warm,'time',types.SimpleNamespace(perf_counter_ns=itertools.count().__next__)):
            leg = warm._collect(*data, lambda q:x, lambda v:(v,'ok',True,1))
        warm._score_attempts(leg, checks)
        self.assertEqual(leg['attempts'][0]['first_control_error_inf_N'], .75)

    @staticmethod
    def leg(reset, objective_delta=0., violation=0.):
        # Test fixture. Deliberately different placeholder time units by leg.
        attempts = [dict(index=i, status='ok', first_control_N=[float(i)],
                         objective=f+objective_delta, constraint_violation_N=violation,
                         rel_ineq_violation=violation, rel_eq_violation=None)
                    for i,f in enumerate([0., -1.5])]
        return dict(complete=True, median_ms=2. if reset else 1., median_iters=3,
                    attempts=attempts, initialization=[])

    def test_gate_fixed_and_checked_across_all_repeats(self):
        # An inaccurate baseline cannot relax the gate. The final repetition
        # alone would pass the gate and must not hide the first failure.
        def batch(bad):
            return dict(reset=self.leg(True,objective_delta=1e-5 if bad else 0.),
                        warm=self.leg(False,violation=2e-7 if bad else 0.)), {}
        with patch.object(warm,'legs_osqp',side_effect=[batch(True),batch(False)]) as run:
            row = warm.osqp_check_termination_probe(*self.data, intervals=[1], reps=2)['1']
        self.assertEqual(run.call_count, 2)
        self.assertTrue(row['complete'])
        self.assertFalse(row['ratio_valid'])
        self.assertIsNone(row['warm_start'])
        self.assertIsNone(row['iter_ratio'])
        self.assertEqual(row['quality']['n_outside_numerical_gate'], {'reset':2,'warm':2})
        self.assertFalse(row['quality']['obj_ok'])
        self.assertFalse(row['quality']['feasibility_comparable'])

    def test_interval_ratios_are_within_interval_only(self):
        def run(*args,check_termination,include_cold):
            self.assertFalse(include_cold)
            reset, kept = self.leg(True), self.leg(False)
            reset['median_ms'] *= check_termination
            kept['median_ms'] *= check_termination
            return {'reset':reset,'warm':kept}, {}
        with patch.object(warm,'legs_osqp',side_effect=run):
            out = warm.osqp_check_termination_probe(*self.data)
        for ct in ('25','1'):
            self.assertTrue(out[ct]['ratio_valid'])
            self.assertEqual(out[ct]['warm_start'], 2.)

    @unittest.skipUnless(all(importlib.util.find_spec(k) for k in ('daqp','osqp')), 'requires DAQP and OSQP')
    def test_real_sequence_and_probe_accounting(self):
        P,G,h,qs,info = warm.closed_loop_sequence(steps=4, horizon=2, sigma=2e-5)
        checks = warm.numerical_reference(P,G,h,qs)
        for r,s in zip(checks['steps'], info['reference_attempts']):
            np.testing.assert_allclose(r['first_control_N'],s['first_control_N'],atol=1e-6,rtol=0)
        with patch.object(warm,'time',types.SimpleNamespace(perf_counter_ns=itertools.count().__next__)):
            probe = warm.osqp_check_termination_probe(P,G,h,qs,checks=checks,reps=2)
        for ct in ('25','1'):
            for leg in ('reset','warm'):
                runs = probe[ct][leg]['repetitions']
                self.assertEqual(len(runs), 2)
                errors = []
                for run in runs:
                    self.assertTrue(run['complete'])
                    self.assertEqual(len(run['initialization']), 1)
                    self.assertEqual(run['n_ok'], 4)
                    for attempt,ref in zip(run['attempts'],checks['steps']):
                        err = np.abs(np.subtract(attempt['first_control_N'],ref['first_control_N'])).max()
                        self.assertEqual(attempt['first_control_error_inf_N'], err)
                        errors.append(err)
                self.assertEqual(max(errors), probe[ct]['quality']['first_control_error_inf_N_max'][leg])


if __name__ == '__main__':
    unittest.main()
