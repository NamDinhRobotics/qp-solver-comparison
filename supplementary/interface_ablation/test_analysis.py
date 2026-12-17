"""Test offline statistics on analytical fixtures. No observed timings used."""
import unittest

import numpy as np

from . import REPEATS
from .analyze import analyze, check_record, estimate


class InterfaceAnalysis(unittest.TestCase):
    def test_constant_contrast(self):
        unit = np.ones((3, REPEATS))
        answer = estimate(2 * unit, unit, 42)
        self.assertEqual(answer['paired_ratio']['bootstrap95'], [2., 2.])
        self.assertEqual(answer['paired_delta_us']['median'], 1000.)

    def test_pairing_preserved_with_unequal_baselines(self):
        baseline = np.arange(1, 3*REPEATS+1, dtype=float).reshape(3, REPEATS)
        self.assertEqual(estimate(4*baseline, baseline, 97)['paired_ratio']['bootstrap95'], [4., 4.])
        with self.assertRaises(ValueError):
            estimate(baseline[:-1], baseline, 97)

    def test_rejects_smoke_or_partial(self):
        with self.assertRaises(ValueError):
            check_record(dict(schema=1, run=0, timed=True, smoke=True))
        with self.assertRaises(ValueError):
            analyze([])
