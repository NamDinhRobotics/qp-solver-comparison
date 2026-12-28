"""Clock-free policy tests. Optional integration check reads an existing Ubuntu preflight."""
from copy import deepcopy
import os
from pathlib import Path
from types import SimpleNamespace
import unittest
from unittest.mock import patch

import numpy as np
from scipy import sparse

from revision.online.audit import online_gate, read
from revision.online.reference import Reference
from revision.closed_loop.model import DESIRED, HOVER
from .record import ARMS, CONFIG, N, Native, Standing, collect, deliver
from .verify import reason, timers, verify
from .audit import summary


class AlgebraicControl:
    """A stationary feasibility witness for unit tests only. No optimizer or time."""
    def __init__(self):
        self.updates = 0
        self.ok = True

    def setup(self, P, q, A, l, u, **kwargs):
        self.settings = SimpleNamespace(**kwargs)
        self.matrix = A
        self.lower, self.upper = l, u

    def update(self, q, l, u):
        self.updates += 1
        self.lower, self.upper = l, u

    def solve(self, raise_error):
        if raise_error:
            raise AssertionError('unexpected failure mode')
        info = SimpleNamespace(status_val=1 if self.ok else 7,
                               status='solved' if self.ok else 'maximum iterations reached',
                               iter=0, rho_updates=0)
        return SimpleNamespace(x=np.r_[np.tile(DESIRED,N), np.tile(HOVER,N)],
                               y=np.arange(37*N, dtype=float), info=info)


class Policy(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.plant = Standing()
        cls.check = Reference()
        cls.check.check_fixed(cls.plant.fixed())
        cls.stack = sparse.vstack([cls.plant.G, cls.plant.A], format='csc')

    def test_identical_plant_and_inequality_first_split(self):
        m = self.plant
        native = Native('reset', self.stack, AlgebraicControl)
        row, data, command = native.request(m, DESIRED, 1)
        self.assertEqual(vars(native.settings), CONFIG['reset'])
        self.assertTrue(row['setup'])
        self.assertIsNone(row['guess_from'])
        self.assertTrue(np.isneginf(native.solver.lower[:24*N]).all())
        np.testing.assert_array_equal(native.solver.upper[:24*N], m.h)
        for limits in (native.solver.lower, native.solver.upper):
            np.testing.assert_array_equal(limits[24*N:], self.check.rhs(DESIRED))
        np.testing.assert_array_equal(data['z'], np.arange(24*N))
        np.testing.assert_array_equal(data['y'], np.arange(24*N,37*N))
        np.testing.assert_array_equal(command, HOVER)
        self.assertTrue(online_gate(self.check, dict(row, arm='reset', t=0),
                                    dict(data, state=DESIRED)))
        data['b'][0] += 1.
        with self.assertRaisesRegex(ValueError, 'initial dynamics constraint'):
            online_gate(self.check, dict(row, arm='reset', t=0), dict(data,state=DESIRED))

    def test_invalid_and_failed_are_distinct_for_retention(self):
        n = Native('retained', self.stack, AlgebraicControl)
        n.request(self.plant, DESIRED, 0)
        state = DESIRED.copy()
        state[5] += .01
        invalid, d, action = n.request(self.plant, state, 1)
        self.assertFalse(invalid['passed'])
        self.assertTrue(invalid['found'])
        self.assertIsNone(action)
        self.assertEqual(invalid['guess_from'], 0)
        self.assertEqual(n.solver.updates, 1)
        self.assertFalse(online_gate(self.check, dict(invalid, arm='retained', t=1),
                                     dict(d,state=state)))
        n.solver.ok = False
        failed, _, _ = n.request(self.plant, DESIRED, 2)
        self.assertEqual(failed['guess_from'], 1)
        self.assertFalse(failed['found'])
        self.assertIsNone(n.solver)
        rebuilt, _, _ = n.request(self.plant, DESIRED, 3)
        self.assertTrue(rebuilt['setup'])
        self.assertIsNone(rebuilt['guess_from'])

    def test_hold_and_decision_partition(self):
        start = (DESIRED.copy(), HOVER.copy(), -1)
        late, track = deliver(self.plant, 'deadline', 0, 0, HOVER+.01, True, start)
        self.assertFalse(late['accepted'])
        self.assertEqual(late['last_accepted'], -1)
        np.testing.assert_array_equal(late['command'], HOVER)
        new, track = deliver(self.plant, 'deadline', 1, 1, HOVER+.01, False, track)
        held, _ = deliver(self.plant, 'deadline', 2, 2, None, False, track)
        self.assertEqual(held['last_accepted'], 1)
        self.assertEqual(held['command'], new['command'])
        for valid,missed,tag in ((False,True,'invalid_late'), (False,False,'invalid'),
                                 (True,True,'valid_late'), (True,False,'delivered')):
            self.assertEqual(reason(dict(t=1,passed=valid,late=missed)), tag)

    def test_primes_order_exit_and_no_clocks(self):
        forbidden = AssertionError('clock or sleep in functional control')
        with patch('revision.persistent.record.perf_counter_ns', side_effect=forbidden), \
                patch('revision.persistent.record.sleep',side_effect=forbidden):
            for run in range(3):
                calls, paths, _ = collect(self.plant, run, AlgebraicControl, False)
                order = ARMS[run:]+ARMS[:run]
                self.assertEqual([(c['arm'],c['t']) for c in calls[:6]],
                                 [(a,t) for t in (-1,0) for a in order])
                self.assertTrue(all(c['setup'] for c in calls[:6]))
                timers({'timed':False}, calls)
                calls[0]['late'] = False
                with self.assertRaisesRegex(ValueError,'functional clock'):
                    timers({'timed':False}, calls)
                for arm in order:
                    path = paths[arm]
                    self.assertTrue(path[-1]['marker'])
                    self.assertFalse(any(p['marker'] for p in path[:-1]))
                    self.assertTrue(path[-1]['age'] > 0)
                    for r in calls:
                        if r['arm'] != arm or r['t'] <= 0:
                            continue
                        self.assertEqual(r['setup'], arm=='fresh')
                        self.assertEqual(r['guess_from'] is not None, arm=='retained')


@unittest.skipUnless(os.environ.get('RICO_PERSISTENT_CHECK'), 'requires an Ubuntu --check-only path')
class Preflight(unittest.TestCase):
    def test_real_feedback_and_rejection(self):
        info, calls, paths, arrays = read(Path(os.environ['RICO_PERSISTENT_CHECK']))
        self.assertFalse(info['timed'])
        ref = Reference()
        valid, tracks = verify(info, calls, paths, arrays, ref)
        report = summary(valid, {(info['run'],a):v for a,v in tracks.items()})
        self.assertEqual(report['priming'],3)
        self.assertEqual(report['requests'],len(calls)-3)
        self.assertTrue(report['common_steps']>0)
        for a in ARMS:
            self.assertIsNone(report['policies'][a]['observed']['late'])
        bad = deepcopy(paths)
        bad['fresh'][0]['command'][0] += 1.
        with self.assertRaisesRegex(ValueError, 'delivery mismatch'):
            verify(info, calls, bad, arrays, ref)
        bad = deepcopy(calls)
        bad[3]['guess_from'] = 1
        with self.assertRaisesRegex(ValueError, 'incorrect OSQP state reuse'):
            verify(info, bad, paths, arrays, ref)


if __name__ == '__main__':
    unittest.main()
