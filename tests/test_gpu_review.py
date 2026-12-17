import unittest
from review_gpu import audit


class CheckGPU(unittest.TestCase):
    def test_reject_unavailable(self):
        with self.assertRaises(ValueError):
            audit({'status':'cupy_unavailable'})

    def test_reject_missing_raw_samples(self):
        probe={'status':'ok','kind':'gpu_microbenchmark_not_qp_solve',
               'gpu':'fixture','cupy':'fixture','driver_version':1,'runtime_version':1,
               'kernel_launch':{'samples_ms':[]}}
        with self.assertRaisesRegex(ValueError,'sample count'):
            audit(probe)
