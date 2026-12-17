"""Execute the actual archived timing functions to demonstrate the repaired bug."""
import ast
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


class OriginalCounterexample(unittest.TestCase):
    def test_actual_baseline_accepts_99_failures_when_last_solve_succeeds(self):
        try:
            text = subprocess.check_output(
                ['git', '-C', str(ROOT), 'show', BASELINE + ':run_bench.py'],
                text=True, stderr=subprocess.PIPE)
        except subprocess.CalledProcessError:
            self.skipTest('baseline Git object unavailable; fetch the audited commit to run this comparison')
        tree = ast.parse(text)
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
