import unittest
from .runtime_checks import blas_inventory


class Inventory(unittest.TestCase):
    def test_order_only(self):
        a = dict(api='openblas',version='0.3.15',threads=1)
        b = dict(a,version='0.3.31.dev')
        self.assertEqual(blas_inventory([a,b]),blas_inventory([b,a]))
        for changed in [[a], [b,b], [a,a,b], [b,dict(a,threads=2)], [b,dict(a,api='other')]]:
            self.assertNotEqual(blas_inventory([a,b]),blas_inventory(changed))
