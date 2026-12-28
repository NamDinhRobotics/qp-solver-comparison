"""Clock-free policy tests and an optional end-to-end replay on the solver stack."""
import contextlib
from copy import deepcopy
from importlib.util import find_spec
import io
from pathlib import Path
import tempfile
from types import SimpleNamespace
import unittest
from unittest.mock import patch

import numpy as np

from .audit import audit
from .protocol import ARMS, FRESH, HORIZONS, RETAIN, SOLVED, schedule
from .record import collect, group
from .verify import verify_arm


def answer(x=0., status=SOLVED):
    return SimpleNamespace(status=status, iters=1, x=np.full(12, x),
                           y=np.empty(0), z=np.zeros(24))


class Dispatch:
    """Exercise control flow with explicit triggers. Never records clock values."""
    sparse = False

    def __init__(self, replies, leg='warm'):
        self.leg = leg
        self.backend = None
        self.replies = iter(replies)

    def prepare(self, t, switch):
        self.fresh = self.backend is None

    def solve(self):
        if self.fresh:
            self.backend = SimpleNamespace(settings=SimpleNamespace(initial_guess=FRESH))
        self.mode = self.backend.settings.initial_guess
        result = next(self.replies)
        if isinstance(result, Exception):
            raise result
        return result

    @staticmethod
    def extract(value):
        return value


class Decisions(unittest.TestCase):
    def setUp(self):
        # Unit tests need only an explicit small box and a zero reference.
        self.m = SimpleNamespace(name='stress', N=1, seed=0, P=np.eye(12),
                                 G=np.vstack([np.eye(12), -np.eye(12)]),
                                 Sx=np.eye(13), Su=np.zeros((13,12)), Q=np.eye(13))
        self.d = dict(h=np.ones((2,24)), b=np.zeros((2,13)), q=np.zeros((2,12)),
                      x0=np.zeros((2,13)), goal=np.zeros((2,13)), ref=np.zeros((2,12)),
                      stance=np.ones((2,1,4), dtype=bool))
        self.refs = [dict(objective=0., tracking=0., window='other', changed=0,
                          command_jump=False) for _ in range(2)]
        self.clock = patch('revision.recovery.record.perf_counter_ns',
                           side_effect=AssertionError('clock in a unit test'))
        self.clock.start()
        self.addCleanup(self.clock.stop)

    def solve(self, path, t=0):
        row, arrays = group(path, self.m, self.d, t, False, False, RETAIN)
        self.assertIsNone(row['total_ns'])
        self.assertTrue(all(c['ns'] is None for c in row['attempts']))
        return row, arrays

    def test_deterministic_split(self):
        for run in range(3):
            all_cases = schedule(run, HORIZONS)
            self.assertEqual(len(set(all_cases)), 8)
            self.assertEqual(schedule(run, [20,40]), [k for k in all_cases if k[1] in (20,40)])

    def test_each_trigger_and_fresh_retry(self):
        invalid = answer()
        invalid.x = invalid.x[:-1]
        bad_dual = answer()
        bad_dual.z[2] = np.nan
        for first, reason in [(answer(status='PROXQP_MAX_ITER_REACHED'), 'status'),
                              (answer(status='PROXQP_PRIMAL_INFEASIBLE'), 'status'),
                              (answer(3.), 'primal'), (answer(np.nan), 'nonfinite'),
                              (invalid, 'shape'), (bad_dual, 'nonfinite'),
                              (RuntimeError('control-flow test'), 'exception')]:
            for leg in ('reset','warm'):
                p = Dispatch([answer(),first,answer(),answer()], leg)
                self.solve(p)
                group1, raw = self.solve(p, 1)
                self.assertTrue(group1['accepted'])
                a, b = group1['attempts']
                self.assertEqual(a['reason'], reason)
                self.assertFalse(a['setup'])
                self.assertTrue(b['setup'])
                self.assertEqual(b['mode'], FRESH)
                self.assertEqual(len(raw[0]), 0 if reason == 'exception' else 3)
                after = self.solve(p, 1)[0]['attempts'][0]
                self.assertFalse(after['setup'])
                self.assertEqual(after['mode'], RETAIN if leg == 'warm' else FRESH)

    def test_twice_rejected_next_step_is_fresh(self):
        p = Dispatch([answer(2.), answer(2.), answer()])
        r, _ = self.solve(p)
        self.assertFalse(r['accepted'])
        self.assertEqual(len(r['attempts']), 2)
        self.assertIsNone(p.backend)
        self.assertTrue(self.solve(p, 1)[0]['attempts'][0]['setup'])

    def test_a_cost_failure_cannot_trigger_a_retry(self):
        p = Dispatch([answer(), answer(.1), answer(2.), answer()])
        prime, v0 = self.solve(Dispatch([answer()]))
        step, v1 = self.solve(p)
        second, v2 = self.solve(p, 1)
        arm = dict(warmup=prime, steps=[step, second], form='condensed', leg='warm')
        v = {f'{i}_{j}_{k}':x for i, vs in enumerate((v0,v1,v2), -1)
             for j, rec in enumerate(vs) for k,x in rec.items()}
        rows = verify_arm(arm, v, self.m, self.d, self.refs, False)
        self.assertTrue(rows[-1]['online'])
        self.assertFalse(rows[-1]['quality'])
        self.assertEqual(len(rows[-1]['attempts']), 1)
        for change in ('clock','retry','status','setup'):
            broken = deepcopy(arm)
            last = broken['steps'][-1]
            if change == 'clock':
                last['total_ns'] = 0
            elif change == 'retry':
                last['attempts'] *= 2
            elif change == 'status':
                last['attempts'][0]['status'] = 'PROXQP_PRIMAL_INFEASIBLE'
            else:
                last['attempts'][0]['setup'] = True
            with self.assertRaises(ValueError):
                verify_arm(broken, v, self.m, self.d, self.refs, False)
        v['1_0_x'][0] = 9.
        with self.assertRaises(ValueError):
            verify_arm(arm, v, self.m, self.d, self.refs, False)


@unittest.skipUnless(all(find_spec(x) for x in ('threadpoolctl', 'quadprog', 'proxsuite',
                                                'daqp', 'qpsolvers', 'osqp')),
                     'requires the full dynamic solver environment')
class Integration(unittest.TestCase):
    def test_unmeasured_recovery_and_primary_pairing(self):
        from revision.dynamic.__main__ import main as primary
        no_clock = AssertionError('clock or pause in a functional test')
        with tempfile.TemporaryDirectory(dir=Path(__file__).parent) as scratch, \
                contextlib.redirect_stdout(io.StringIO()), \
                patch('revision.recovery.record.perf_counter_ns', side_effect=no_clock), \
                patch('revision.recovery.record.rest_after', side_effect=no_clock), \
                patch('revision.dynamic.sequence.perf_counter_ns', side_effect=no_clock), \
                patch('revision.dynamic.adapters.perf_counter_ns', side_effect=no_clock):
            root = Path(scratch)
            d = root/'direct'
            for name in ('stress','trot'):
                with patch('sys.argv', ['dynamic','--check-only','--smoke','--run','0',
                           '--scenario',name,'--horizon','10','--out',str(d/name)]):
                    primary()
            path = root/'recovery'
            collect(path, 0, [10], timed=False, smoke=True)
            with self.assertRaises(FileExistsError):
                collect(path, 0, [10], timed=False, smoke=True)
            result = audit([path], [d], root/'report', partial=True)
            self.assertFalse(result['complete'])
            self.assertEqual(result['totals']['updates']['groups'], 2*len(ARMS)*8)
            self.assertTrue(all(x['qualified_ratio'] is None for x in result['ratios']))
            with self.assertRaises(ValueError):
                audit([path], [d], root/'not-complete')
            file = d/'stress'/'sequence.npz'
            with file.open('ab') as f:
                f.write(b'changed')
            with self.assertRaisesRegex(ValueError, 'primary file changed'):
                audit([path], [d], root/'invalid', partial=True)


if __name__ == '__main__':
    unittest.main()
