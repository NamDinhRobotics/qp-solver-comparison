"""Small deterministic unit fixtures only. No benchmarks or host sensors required."""
import csv
import itertools
import tempfile
import unittest
from pathlib import Path
import numpy as np

from repro_measurement import latency
from supplementary.common import save
from supplementary.crossover_sensitivity.analyze import directions, panels
from supplementary.hotstart_validation.analyze import validate
from supplementary.matched_accuracy.analyze import compare
from supplementary.quiet import gates, cpuset
from .paired import crossed, block_ratio
from .__main__ import guards


class Analysis(unittest.TestCase):
    def test_guard_limits(self):
        self.assertEqual(cpuset('4-5,7,9-11'), {4, 5, 7, 9, 10, 11})
        self.assertEqual(gates(.5, .01, .01, 1, 79000, 0), (True, True))
        self.assertEqual(gates(1.5, 1, .01, 1, 83000, 0), (False, True))
        for load in ((1, 1, .25, 1, 83000, 0), (2, 1, 0, 1, 30000, 0),
                     (.1, 0, 0, 0, 30000, 0), (.1, 0, 0, 1, 90000, 0),
                     (.1, 0, 0, 1, 30000, 1)):
            self.assertEqual(gates(*load), (False, False))

    def test_guard_contradiction_and_short_wait(self):
        with tempfile.TemporaryDirectory() as d:
            p = Path(d)
            save(p/'decision.json', dict(decision='eligible', exit_code=0,
                 argv=['python', '-m', 'supplementary.suite', '--run', '0'],
                 launch='2026-01-01T00:02:00+00:00', ended='2026-01-01T00:02:05+00:00',
                 started='2026-01-01T00:00:00+00:00', cpu=4, siblings=[5]))
            for waits, temp in [(23, 81000), (24, 90000), (24, 81000)]:
                with (p/'load.csv').open('w') as f:
                    w = csv.writer(f)
                    w.writerow('utc phase cores_busy cpu_busy sibling_busy ac temp_mC throttle_ms quiet valid'.split())
                    for i in range(1, waits+1):
                        w.writerow([f'2026-01-01T00:{5*i//60:02}:{5*i%60:02}+00:00',
                                    'wait', .1, 0, 0, 1, 61000, 0, 1, 1])
                    w.writerow(['2026-01-01T00:02:05+00:00', 'measure', 1, 1, 0, 1, temp, 0, 0, 1])
                if waits < 24 or temp == 90000:
                    with self.assertRaises(ValueError):
                        guards(p, 'suite', 0)
                else:
                    self.assertEqual(guards(p, 'suite', 0)['measure_samples'], 1)
                    with self.assertRaises(ValueError):
                        guards(p, 'suite', 1)

    def test_uncertainty_keeps_pairs(self):
        vals = np.arange(1, 101)
        ratio = block_ratio(vals * 2, vals)
        self.assertEqual(ratio['ci95'], [2, 2])
        grid = np.arange(1, 16).reshape(3, 5)
        self.assertEqual(crossed(grid), crossed(grid))
        self.assertEqual(crossed(grid)['per_run'], [3, 8, 13])
        for x in [grid[:2], grid[:, :1], grid * np.nan]:
            with self.assertRaises(ValueError):
                crossed(x)
        with self.assertRaises(ValueError):
            block_ratio(vals[:10], vals[:10])

    def test_panel_depends_on_roster(self):
        self.assertEqual(directions({8:.5, 9:1.1, 10:1, 11:.1, 13:2}), [[8,9]])
        plan = list(itertools.product(range(3), range(5), [9]))
        table = {k:{('sparse','both'):dict(complete=True, ms=2),
                    ('condensed','both'):dict(complete=True, ms=4),
                    ('condensed','only'):dict(complete=True, ms=1)} for k in plan}
        gen = {k:dict(sparse=1, condensed=2) for k in plan}
        self.assertEqual(panels(table,gen,9,'complete')['median'], .5)
        self.assertEqual(panels(table,gen,9,'complete',['both'])['median'], 2)
        self.assertEqual(panels(table,gen,9,'complete',include_build=True)['median'], 1)
        self.assertIsNone(panels(table,gen,9,'complete',['only']))

    def test_one_bad_step_excludes_speed_claim(self):
        row = dict.fromkeys(('first_force_err_N', 'cost_error', 'primal', 'violation_N',
                'stationarity_inf', 'stationarity_rel', 'complementarity_inf', 'negative_multiplier'), 0.)
        row.update(ok=True, passed=True, status='solved', iterations=2)
        legs = {k:{w:dict(attempts=[dict(row, ms=1 if w else 2) for i in range(60)])
                   for w in (False, True)} for k in itertools.product(range(3), range(5))}
        self.assertEqual(compare(legs)['screened_ratio'], 2)
        legs[2,4][True]['attempts'][-1].update(passed=False, cost_error=.1)
        bad = compare(legs)
        self.assertEqual(bad['warm']['outside'], 1)
        self.assertEqual(bad['raw_reset_over_warm']['median'], 2)
        self.assertIsNone(bad['screened_ratio'])
        self.assertEqual(bad['by_seed']['4']['warm']['outside'], [0,0,1])
        legs[2,4][True]['attempts'].pop()
        self.assertNotIn('raw_reset_over_warm', compare(legs))

    def test_native_tail_and_corruption(self):
        times = list(range(1, 11))
        row = dict(n_expected=10, n_attempted=10, n_unattempted=0, n_ok=10,
                   n_failed=0, status='ok', initialization=[], warmup=[dict(ok=True)]*3,
                   attempts=[dict(ok=True, ms=t, objective=1, rel_violation=0) for t in times])
        row.update(latency(times))
        self.assertIsNone(validate(row,10)['p99_ms'])
        row['median_ms'] += 1
        with self.assertRaises(ValueError):
            validate(row,10)

    def test_osqp_dual_sign_and_force(self):
        try:
            from supplementary.matched_accuracy.__main__ import score
        except ImportError as exc:
            self.skipTest(str(exc))
        P = np.eye(12)
        G = P[:1]
        h = np.array([1.])
        q = -2*G[0]
        ref = dict(objective=-1.5, first_control_N=G[0])
        good = score(P,G,h,q,G[0],h,ref)
        self.assertTrue(good['passed'])
        self.assertEqual(good['stationarity_inf'], 0)
        bad = score(P,G,h,q,2*G[0],-h,ref)
        self.assertFalse(bad['passed'])
        self.assertEqual(bad['first_force_err_N'], 1)
        self.assertEqual(bad['negative_multiplier'], 1)
