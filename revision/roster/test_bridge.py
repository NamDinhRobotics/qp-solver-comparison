"""Functional tests. This suite never collects or reports performance samples."""
from copy import deepcopy
import os
from pathlib import Path
import unittest
from unittest.mock import patch

import numpy as np
from . import bridge


class Boundary(unittest.TestCase):
    def test_manifest_inputs_and_lock(self):
        self.assertEqual(set(bridge.pins()), {'eigen', 'qpOASES', 'qpmad', 'eiquadprog',
                                               'jrl-cmakemodules'})
        for key in bridge.pins().values():
            self.assertRegex(key, r'^[0-9a-f]{40}$')
        for path, sha in bridge.sources().items():
            self.assertFalse(Path(path).is_absolute())
            self.assertRegex(sha, r'^[0-9a-f]{64}$')

    def test_conversion_and_shape_rejection_before_dispatch(self):
        x = np.arange(24, dtype=np.float32).reshape(4,6)[:,::2]
        y = bridge._dense(x)
        self.assertTrue(y.flags.c_contiguous and y.flags.aligned)
        self.assertEqual(y.dtype, np.dtype(np.float64))
        np.testing.assert_array_equal(x,y)
        with self.assertRaises(TypeError):
            bridge._dense(np.ones((2,2),dtype=complex))
        with patch.object(bridge, '_LIB', object()):
            for args in [('unknown',np.eye(2),[0,0],np.eye(2),[1,1]),
                         ('qpmad',np.eye(2),[0],np.eye(2),[1,1]),
                         ('qpmad',np.eye(2),[0,0],np.eye(2),[1]),
                         ('qpmad',np.eye(2),[[0],[0]],np.eye(2),[1,1])]:
                with self.assertRaises(ValueError):
                    bridge.solve(*args)

    def test_no_implicit_load(self):
        with patch.object(bridge, '_LIB', None):
            with self.assertRaisesRegex(RuntimeError, 'before'):
                bridge.solve('qpmad',np.eye(1),[0.],np.eye(1),[1.])


@unittest.skipUnless(os.getenv('RICO_ROSTER_LIB'), 'requires the compiled Linux bridge')
class Linked(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.record = bridge.prepare()

    def test_manifest_and_options(self):
        meta = self.record
        self.assertEqual(meta, bridge.prepare())
        self.assertEqual(meta['settings']['qpOASES']['nWSR'], 10000)
        self.assertEqual(meta['options'][7]['option'], 'initialStatusBounds')
        self.assertEqual(meta['options'][7]['mpc'], 0)
        path = Path(os.environ['RICO_ROSTER_LIB']).resolve()
        self.assertEqual(meta['manifest_sha256'],bridge.digest(path.parent/'build.json'))
        if meta['archive_mode'] == 'private-pic-rebuild':
            self.assertIn('-fPIC', meta['pic_cxxflags'])
        else:
            self.assertEqual(meta['linked_archive'], meta['original_archive'])
        modified = deepcopy(meta)
        modified['binary'] = 'changed'
        with self.assertRaisesRegex(ValueError, 'mismatch'):
            bridge.verify(modified, path)

    def check_success(self, name, data):
        x, ok, status, count = bridge.solve(name, *data)
        self.assertTrue(ok, status)
        self.assertEqual(status, bridge.SUCCESS[name])
        self.assertEqual(x.shape, data[1].shape)
        self.assertTrue(np.isfinite(x).all())
        if name in ('qpOASES','qpoases_mpc'):
            self.assertTrue(0 <= count <= 10000)
        else:
            self.assertIsNone(count)
        return x

    def test_active_constraint_and_immutable_strided_inputs(self):
        # Exact optimum (1,1), with multiplier 1/2 on 2x+y <= 3.
        P = np.asfortranarray([[4.,1.],[1.,2.]])
        q = np.array([-3.5,-6.])[::-1]
        G = np.array([[2.,-1.,0.,0.],[1.,0.,-1.,1.]]).T
        h = np.array([3.,0.,0.,4.])
        data = (P,q,G,h)
        original = [x.copy() for x in data]
        for a in data:
            a.flags.writeable = False
        for name in (*bridge.METHODS, 'qpoases_mpc'):
            x = self.check_success(name, data)
            np.testing.assert_allclose(x,[1.,1.],rtol=0,atol=1.e-7)
            for a, b in zip(data,original):
                np.testing.assert_array_equal(a,b)

    def test_invalid_and_inconsistent_data(self):
        for name in bridge.METHODS:
            for q, h in [([np.nan,0.], [1.,1.]), ([0.,0.], [0.,-1.])]:
                x, ok, status, _ = bridge.solve(name, np.eye(2), q, [[1.,0.],[-1.,0.]], h)
                self.assertFalse(ok, status)
                self.assertIsNone(x)
                self.assertNotEqual(status, bridge.SUCCESS[name])
                if not np.isfinite(q).all():
                    self.assertIn('bridge=-2', status)

    def test_condensed_mpc_against_checked_kkt_point(self):
        import problems
        import reference_qp
        p = problems.srbd_mpc(horizon=10, seed=0, form='condensed')
        P,q,G,h = (p[k] for k in ('P_dense','q','G_dense','h'))
        target = reference_qp.solve(p,q)['optimum']
        for name in bridge.METHODS:
            x = self.check_success(name, (P,q,G,h))
            self.assertLessEqual(np.max(G@x-h)/max(1.,np.max(abs(h))),1.e-7)
            self.assertLessEqual(abs(.5*x@P@x + q@x - target)/max(1.,abs(target)),1.e-6)


if __name__ == '__main__':
    unittest.main()
