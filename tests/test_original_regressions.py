"""Execute the actual archived timing functions to demonstrate the repaired bug."""
import ast
import hashlib
from pathlib import Path
import statistics
import subprocess
import sys
import time
import types
import unittest

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
import repro_measurement

BASELINE = 'c0fefbed89a6d5fd8384a32bba1d34a6e541053d'


ARCHIVED_SHA256 = '140c856a8e2d1c6eef2e435f5f3b6b3fd239826db6740abbb74b60433aa77eaf'


def baseline_source():
    # The published source ZIP has no .git. Use the byte-identical historical
    # blob if the original Git object is unavailable and verify either source.
    try:
        raw = subprocess.check_output(
            ['git', '-C', str(ROOT), 'show', BASELINE + ':run_bench.py'],
            stderr=subprocess.PIPE)
    except (subprocess.CalledProcessError, FileNotFoundError):
        raw = (ROOT / 'tests/fixtures/run_bench_c0fefbe.py.txt').read_bytes()
    if hashlib.sha256(raw).hexdigest() != ARCHIVED_SHA256:
        raise ValueError('Unexpected baseline source')
    return raw.decode('utf-8')


class OriginalCounterexample(unittest.TestCase):
    def test_actual_baseline_accepts_99_failures_when_last_solve_succeeds(self):
        tree = ast.parse(baseline_source())
        names = {'timed_solves', 'quality', 'summarise', 'bench_instance'}
        selected = [node for node in tree.body if isinstance(node, ast.FunctionDef) and node.name in names]
        self.assertEqual(len(selected), len(names))
        problem = types.SimpleNamespace(P=np.eye(1), q=np.array([-2.]),
            G=-np.eye(1), h=np.zeros(1), A=None, b=None)
        success = types.SimpleNamespace(found=True, x=np.array([2.]),
            primal_residual=lambda: 0., dual_residual=lambda: 0., duality_gap=lambda: 0.)
        failure = types.SimpleNamespace(found=False, x=None)
        sequence = [failure] * 102 + [success]  # 3 warm-ups, 99 failures, 1 success
        scope = {'time': time, 'statistics': statistics, 'np': np,
                 'solve_problem': lambda *args, **kw: sequence.pop(0),
                 'make_problem': lambda *args, **kw: problem,
                 'relative_residual': lambda *args: (0., None)}
        module = ast.Module(body=selected, type_ignores=[])
        exec(compile(module, 'archived_run_bench.py', 'exec'), scope)
        legacy = scope['bench_instance']({}, ['fixture'], 100, None)['fixture']
        self.assertEqual(legacy['status'], 'ok')
        self.assertEqual(legacy['n'], 100)
        self.assertTrue(legacy['found'])
        self.assertEqual(sequence, [])
        sequence = [failure] * 102 + [success]
        corrected, _ = repro_measurement.measure(problem,
            lambda *args, **kw: sequence.pop(0), 100, 3)
        self.assertEqual(corrected['n_ok'], 1)
        self.assertEqual(corrected['n_failed'], 99)
        self.assertEqual(corrected['warmup_failed'], 3)
        self.assertEqual(corrected['status'], 'partial_failure')
        self.assertNotIn('median_ms', corrected)


if __name__ == '__main__':
    unittest.main()
