"""Host-only invariants for the one-warp source and its arithmetic model."""
import unittest

import numpy as np

from .check import project, tree
from .generate import DIGESTS, FROZEN, generated, sha


class TestWarp(unittest.TestCase):
    def test_harness_unchanged(self):
        files = generated()
        old = (FROZEN/'wbc.cu').read_bytes()
        new = files['wbc.cu']
        self.assertEqual(sha(old), DIGESTS['wbc.cu'])
        self.assertTrue(new.startswith(old[:old.index(b'__global__ void gpu_solve(')]))
        cut = b'__global__ void blank()'
        driver = new[new.index(cut):]
        self.assertEqual(driver.count(b',32,0,stream>>>'), 2)
        self.assertEqual(driver.replace(b',32,0,stream>>>', b',64,0,stream>>>'),
                         old[old.index(cut):])
        for key in ('__main__.py', 'build.sh'):
            self.assertEqual(sha(files[key]), DIGESTS[key])

    def test_warp_reduction(self):
        data = np.random.default_rng(374).normal(size=(15, 12))
        lanes = np.pad(data, ((0, 0), (0, 20)))
        for stride in (8, 4, 2, 1):
            lanes = lanes + lanes[:, np.arange(32) ^ stride]
        np.testing.assert_array_equal(tree(data), lanes[:, 0])
        np.testing.assert_array_equal(lanes[:, :16], np.repeat(lanes[:, :1], 16, axis=1))

    def test_arbitrary_qr_suffixes(self):
        # For each deletion position, compare a reused prefix with independent
        # least-squares solves of both the primal and the dual systems.
        rng = np.random.default_rng(871)
        B = rng.normal(size=(48, 12))
        rhs = rng.normal(size=(4, 48))
        rows = rng.permutation(48)[:12].tolist()
        zeros = np.zeros((12, 12))
        Q, R, coords, _, _ = project(B, rhs, rows, 0, zeros, zeros, np.zeros((4, 12)))
        for drop in range(len(rows)):
            active = rows[:drop] + rows[drop+1:]
            _, _, _, u, lam = project(B, rhs, active, drop, Q, R, coords)
            expected = np.linalg.lstsq(B[active], rhs[:, active].T, rcond=None)[0]
            mult = np.linalg.lstsq(B[active].T, -expected, rcond=None)[0]
            np.testing.assert_allclose(u, expected.T, rtol=1.e-10, atol=1.e-10)
            np.testing.assert_allclose(lam, mult.T, rtol=1.e-10, atol=1.e-10)

    def test_singular_working_set_rejected(self):
        a = np.zeros((12, 12))
        with self.assertRaisesRegex(ValueError, 'singular'):
            project(np.eye(12), np.ones((1, 12)), [5, 5], 0, a, a, np.zeros((1, 12)))


if __name__ == '__main__':
    unittest.main()
