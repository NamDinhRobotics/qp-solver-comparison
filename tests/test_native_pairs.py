"""Numerical regressions for both qpOASES presets in the compiled C++ harness."""
import json
import math
import os
from pathlib import Path
import statistics
import subprocess
import tempfile
import unittest


BINARY = os.environ.get("QPBENCH_NATIVE_BINARY")
PRESETS = ("qpOASES", "qpOASES_mpc")


def solve_fixture(warmups, reps, infeasible=False):
    # f(x) = x[0]^2 + 2*x[1]^2 + g'x. For every tested g, the feasible
    # problem has a unique solution on x[0] + x[1] = 2 with both entries > 0.
    inequalities = "2\n2 0 0 4\n-2 -8\n1 0 -1 0\n0 -1" if infeasible else (
        "3\n2 0 0 4\n-2 -8\n-1 0 0 -1 1 1\n0 0 2")
    with tempfile.TemporaryDirectory() as directory:
        path = Path(directory) / "qp.txt"
        path.write_text("2 0 " + inequalities + "\n")
        raw = subprocess.check_output(
            [BINARY, str(reps), str(path)], text=True, timeout=30,
            env=dict(os.environ, QPBENCH_NATIVE_WARMUP=str(warmups)))
    return {row["solver"]: row for row in json.loads(raw)}


def analytic_values(r):
    g0 = -2 * (1 + 1e-3 * math.sin(.1 * r))
    g1 = -8 * (1 + 1e-3 * math.sin(.1 * r + 1))
    # Substitute x1=2-x0 and differentiate the resulting scalar objective.
    x0 = (8 - g0 + g1) / 6
    x1 = 2 - x0
    quad = x0*x0 + 2*x1*x1
    return quad + g0*x0 + g1*x1, quad - 2*x0 - 8*x1


@unittest.skipUnless(BINARY and Path(BINARY).is_file(), "set QPBENCH_NATIVE_BINARY after native build")
class NativePairs(unittest.TestCase):
    def test_perturbed_terms_and_actual_paired_aggregates(self):
        # Include r=102, the final gradient of the published 3+100 schedule.
        for warmups, reps in [(0, 3), (3, 100)]:
            rows = solve_fixture(warmups, reps)
            for preset in PRESETS:
                with self.subTest(preset=preset, warmups=warmups):
                    hot = rows[preset + "_hotstart"]
                    reset = hot["paired_reset"]
                    qa = hot["pair_quality"]
                    self.assertTrue(qa["complete"])
                    self.assertEqual(qa["n_paired"], reps)
                    self.assertEqual(len(hot["initialization"]), 1)
                    self.assertEqual(reset["initialization"], [])
                    self.assertEqual(hot["timing_scope"], reset["timing_scope"])
                    self.assertAlmostEqual(rows[preset]["objective"], -25/3, places=7)
                    for leg in (hot, reset):
                        self.assertEqual(leg["status"], "ok")
                        self.assertEqual(leg["n_expected"], reps)
                        self.assertEqual(leg["n_attempted"], reps)
                        self.assertEqual(leg["n_ok"], reps)
                        self.assertEqual(len(leg["warmup"]), warmups)
                        self.assertEqual(len(leg["attempts"]), reps)
                        times = sorted(a["ms"] for a in leg["attempts"])
                        self.assertEqual(leg["median_ms"], statistics.median(times))
                        self.assertEqual(leg["p95_ms"], times[round(.95*(reps-1))])
                        self.assertEqual(leg["p99_ms"], times[round(.99*(reps-1))])
                        self.assertEqual(leg["objective"], leg["attempts"][-1]["objective"])
                        for r, a in enumerate(leg["warmup"] + leg["attempts"]):
                            expected, obsolete = analytic_values(r)
                            self.assertEqual(a["linear_term_index"], r)
                            self.assertAlmostEqual(a["objective"], expected, places=7)
                            self.assertLess(a["rel_violation"], 1e-7)
                            if r == 102:
                                self.assertGreater(abs(a["objective"] - obsolete), 1e-4)
                    gaps, diffs = [], []
                    for h, f in zip(hot["attempts"], reset["attempts"]):
                        gap = abs(h["objective"] - f["objective"]) / max(1., abs(f["objective"]))
                        self.assertAlmostEqual(h["rel_objective_difference"], gap, places=14)
                        gaps.append(gap)
                        diffs.append(h["primal_linf_difference"])
                    self.assertAlmostEqual(qa["max_rel_objective_difference"], max(gaps), places=14)
                    self.assertEqual(qa["max_primal_linf_difference"], max(diffs))
                    self.assertLess(max(diffs), 1e-7)

    def test_failed_initialization_stops_chain_but_keeps_fresh_results(self):
        rows = solve_fixture(1, 2, infeasible=True)
        for preset in PRESETS:
            with self.subTest(preset=preset):
                hot = rows[preset + "_hotstart"]
                reset = hot["paired_reset"]
                qa = hot["pair_quality"]
                self.assertFalse(hot["initialization"][0]["ok"])
                self.assertEqual(hot["n_unattempted"], 2)
                self.assertEqual(reset["n_attempted"], 2)
                self.assertEqual(reset["n_failed"], 2)
                self.assertIsNone(reset["median_ms"])
                self.assertIsNone(reset["objective"])
                self.assertFalse(qa["complete"])
                self.assertEqual(qa["n_paired"], 0)
                self.assertIsNone(qa["max_rel_objective_difference"])
                self.assertIsNone(qa["max_primal_linf_difference"])


if __name__ == "__main__":
    unittest.main()
