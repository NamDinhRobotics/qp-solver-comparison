"""Functional regression only. No clocks or reported benchmark samples."""
import contextlib
import importlib.util
import io
import json
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

import numpy as np

from .audit import verify
from .historical import reconstruct
from .sequence import generate, inspect, model, rest_after, supports
from .scoring import score


def available(*dependencies):
    return all(importlib.util.find_spec(name) is not None for name in dependencies)


class RecordedStudy(unittest.TestCase):
    def test_qualification_needs_three_distinct_verified_seeds(self):
        from .analyze import ratio
        def job(seed):
            def path(ns):
                row = dict(success=True, metrics=dict(primal_cost_pass=True, first_error_N=0.),
                           setup=False, iterations=1, ns=ns)
                return dict(warmup={'success':True}, attempts=[row, row])
            return seed, [dict(t=0),dict(t=1)], {('reset',):path(8), ('warm',):path(4)}
        def compare(ids, verified=True):
            return ratio([job(i) for i in ids], ('reset',), ('warm',),
                         lambda r: True, verified=verified)
        for ids in ((0,), (0,1), (0,1,1), (1,2,3)):
            self.assertIsNone(compare(ids)['qualified_ratio'])
            self.assertEqual(compare(ids)['elapsed_ratio'], 2)
        self.assertIsNone(compare((0,1,2), False)['qualified_ratio'])
        self.assertEqual(compare((2,1,0))['qualified_ratio'], 2)

    def test_pacing_formula(self):
        with patch('revision.dynamic.sequence.sleep') as delay:
            rest_after(0)
            delay.assert_called_with(.0005)
            rest_after(3000000)
            self.assertAlmostEqual(delay.call_args.args[0], .003)

    def test_historical_operands(self):
        report = reconstruct(Path(__file__).resolve().parents[2])
        ranges = report['generic_ranges']
        self.assertEqual(set(ranges), {'DAQP', 'OSQP', 'PIQP', 'ProxQP'})
        self.assertEqual(round(min(x['min'] for x in ranges.values()), 3), .896)
        self.assertEqual(round(max(x['max'] for x in ranges.values()), 3), 1.588)
        c = report['cases'][2]
        self.assertEqual(round(c['native']['DAQP']['reset_over_warm'], 2), 1.22)
        self.assertEqual(round(c['native']['ProxQP']['reset_over_warm'], 2), 1.56)
        self.assertIsNone(c['native']['PIQP']['reset_over_warm'])
        self.assertEqual(round(report['cases'][1]['osqp_reset_over_warm']['1'], 2), 6.49)

    def test_schedule_preview(self):
        for t in range(60):
            s = supports('trot', t, 40)
            self.assertTrue(np.all(s.sum(axis=1) == 2))
            self.assertTrue(np.array_equal(s[:, 0], s[:, 3]))
            self.assertTrue(np.array_equal(s[:, 1], s[:, 2]))
            self.assertTrue(np.array_equal(s[1:], supports('trot', t+1, 40)[:-1]))


@unittest.skipUnless(available('quadprog', 'daqp'), 'requires reference wheels')
class Dynamics(unittest.TestCase):
    def test_reference_reproduces_submitted_input_and_rejects_damage(self):
        from warmstart_controlled import closed_loop_sequence
        m = model(10, 'baseline', 0)
        d = generate(m)
        _, _, _, q, _ = closed_loop_sequence(60, 10, seed=0, sigma=1.e-4)
        np.testing.assert_allclose(d['q'], q, rtol=1.e-10, atol=1.e-11)
        refs = inspect(m, d)
        self.assertEqual(sum(r['active'] == 0 for r in refs), 58)
        d['q'][1, 3] += 1.
        with self.assertRaises(ValueError):
            inspect(m, d)

    def test_active_rows_and_lift(self):
        for name in ('stress', 'trot'):
            m = model(10, name, 0)
            d = generate(m, steps=8)
            refs = inspect(m, d)
            if name == 'trot':
                self.assertEqual([r['t'] for r in refs if r['switch']], [6])
                self.assertEqual([r['window'] for r in refs[5:]], ['before','at','after'])
            else:
                self.assertTrue(any(r['friction'] and r['upper'] for r in refs))
            for t, r in enumerate(refs):
                u = d['ref'][t]
                x = np.r_[m.Sx @ d['x0'][t] + m.Su @ u, u]
                z = d['multiplier'][t]
                y = np.zeros(13*m.N)
                metrics = score(m, d, r, t, 'sparse', x, z, y)
                self.assertTrue(metrics['primal_cost_pass'])
                self.assertEqual(metrics['first_error_N'], 0.)
                x[0] += 1.
                self.assertFalse(score(m, d, r, t, 'sparse', x, z, y)['primal_cost_pass'])


@unittest.skipUnless(available('quadprog','daqp','osqp','proxsuite','qpsolvers'),
                     'requires solver environment')
class Paths(unittest.TestCase):
    def test_controlled_replay_and_audit_without_clocks(self):
        from .__main__ import main
        from .analyze import analyze
        with tempfile.TemporaryDirectory() as tmp, contextlib.redirect_stdout(io.StringIO()):
            base = Path(tmp)
            target = base/'check'
            cli = ['dynamic', '--run', '0', '--horizon', '10', '--scenario', 'trot',
                   '--smoke', '--check-only', '--out', str(target)]
            with patch('sys.argv', cli), patch('revision.dynamic.adapters.perf_counter_ns',
                                               side_effect=AssertionError('clock in test')), \
                    patch('revision.dynamic.sequence.perf_counter_ns',
                          side_effect=AssertionError('reference clock in test')), \
                    patch('revision.dynamic.sequence.sleep',
                          side_effect=AssertionError('pacing within check-only')):
                main()
                with self.assertRaises(FileExistsError):
                    main()
            out = analyze([target], base/'summary', partial=True)
            self.assertFalse(out['complete'])
            self.assertFalse(out['timed'])
            self.assertFalse(out['pacing']['enabled'])
            self.assertEqual(out['totals']['attempts'], 252)
            self.assertTrue(all(r['elapsed_ratio'] is None for r in out['ratios']))
            self.assertTrue(all(r['success'] > 0 for r in out['paths']))
            with self.assertRaises(ValueError):
                analyze([target], base/'other')
            p = target/'sparse_osqp_warm.json'
            original = json.loads(p.read_text())
            original['attempts'][1]['t'] = 100
            p.write_text(json.dumps(original))
            with self.assertRaisesRegex(ValueError, 'file mismatch'):
                verify(target)


if __name__ == '__main__':
    unittest.main()
