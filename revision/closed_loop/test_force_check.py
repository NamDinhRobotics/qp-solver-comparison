"""Unit checks on analytic force blocks. No benchmark or timing data."""
import math
from pathlib import Path
import unittest
from unittest.mock import patch

import numpy as np

from . import force_check as fc


class AppliedForces(unittest.TestCase):
    def test_corners_and_holds_are_counted_by_tick_and_foot(self):
        corner = fc.HOVER.copy()
        corner[:6] = [3., -3., 5., 3., 3., 5.]
        row = fc.episode([fc.HOVER, corner, corner], ['hover','new','hold'],
                         fc.TOL, completed=True)
        self.assertEqual((row['outside_ticks'],row['outside_foot_ticks']), (2,4))
        self.assertEqual(row['square_outside_ticks'], 0)
        self.assertEqual(row['events'][0]['feet'], [0,1])
        self.assertAlmostEqual(row['max_circle_excess_N'], 3.*(math.sqrt(2.)-1.))
        self.assertAlmostEqual(row['max_utilization'], math.sqrt(2.))
        clean = fc.episode([fc.HOVER], ['hover'], fc.TOL, completed=False)
        stats = fc.summarize([row,clean])
        self.assertEqual(stats['ticks'], 4)
        self.assertEqual(stats['foot_ticks'], 16)
        self.assertEqual(stats['affected_episodes'], 1)
        self.assertEqual(stats['completed'], 1)
        self.assertEqual(stats['outside_origins'], {'new':1,'hold':1})

    def test_tolerance_and_boundary(self):
        u = np.tile(fc.HOVER, (3,1))
        u[:, :3] = [[3.,0.,5.], [3.+fc.EPS/2,0.,5.], [3.+fc.GATE_N/2,0.,5.]]
        row = fc.episode(u, ['new']*3, fc.GATE_N)
        self.assertEqual(row['outside_ticks'], 1)
        self.assertEqual(row['outside_at_gate_ticks'], 0)
        self.assertEqual(row['square_outside_ticks'], 1)
        with self.assertRaisesRegex(ValueError, 'force tolerance'):
            fc.episode(u, ['new']*3, fc.TOL)

    def test_bad_normal_nonfinite_or_shape(self):
        for z in (0., -1., 4.99, 250.01, np.nan, np.inf):
            u = fc.HOVER.copy()
            u[2] = z
            with self.subTest(z=z), self.assertRaises(ValueError):
                fc.episode([u], ['new'], fc.GATE_N)
        with self.assertRaises(ValueError):
            fc.episode([fc.HOVER[:3]], ['new'], fc.TOL)

    def test_applies_actual_command_and_rejects_wrong_hold(self):
        # An invalid call, a new command, then a valid late and an invalid call.
        # No push occurs on these four ticks. Vertical acceleration only.
        plus = fc.HOVER.copy()
        plus[2::3] += 3.
        state = fc.DESIRED.copy()
        path, calls, arrays = [], [], {}
        for i, (passed,late) in enumerate([(False,False),(True,False),(True,True),(False,False)]):
            arrays[f'{i}_state'] = state.copy()
            arrays[f'{i}_x'] = np.r_[np.zeros(13*fc.N), plus if i==1 else fc.HOVER]
            calls.append(dict(id=i, arm='fresh', t=i, recipients=['deadline'],
                              passed=passed, late=late))
            state[5] += .03*state[11]
            state[11] += .03 if i else 0.
            path.append(dict(t=i,call=i,accepted=i==1,last_accepted=1 if i else -1,
                             initial_hover=not i,age=i-1 if i else None,marker=False,
                             command=(plus if i else fc.HOVER).tolist(),state_after=state.tolist()))
        with patch.object(fc, 'STEPS', len(path)):
            cmd, src, _ = fc.applied('deadline','fresh',path,calls,arrays)
            np.testing.assert_array_equal(cmd[-1], plus)
            self.assertEqual(src, ['hover','new','hold','hold'])
            path[2]['command'] = fc.HOVER.tolist()
            with self.assertRaisesRegex(ValueError, 'command mismatch'):
                fc.applied('deadline','fresh',path,calls,arrays)

    def test_missing_data_is_not_an_empty_success(self):
        root = Path('missing-feedback-root')
        with self.assertRaisesRegex(ValueError, 'missing feedback'):
            fc.audit(root)
        with self.assertRaisesRegex(ValueError, 'no feedback'):
            fc.audit(root, partial=True)


if __name__ == '__main__':
    unittest.main()
