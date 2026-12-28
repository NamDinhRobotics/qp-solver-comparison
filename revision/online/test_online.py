"""Functional tests with no benchmark clock or stored timing samples."""
from types import SimpleNamespace
from unittest.mock import patch
import importlib.util
import json
import unittest

import numpy as np

from .record import (Standing, collect, evaluate, simulate, ARMS, PATHS, DESIRED,
                     HOVER, N, DIM, sources, CONFIG)
from .audit import verify
from .reference import Reference
from .analyze import summary


def untimed_design(run):
    return dict(schema=1, run=run, N=40, steps=120, dt=.03, budget_ns=30_000_000,
                angle_limit_rad=.10, primal_limit=1.e-7, order=list(ARMS[run:]+ARMS[:run]),
                commands=json.loads(json.dumps(CONFIG)), source=sources(),
                timed=False, min_rest_ns=None, started_unix_ns=None, ended_unix_ns=None)


def stub(reference):
    """Exact solution for two settings. Break the state vector in the other."""
    def solver(problem, solver, **kw):
        b = problem[-1]
        state = np.linalg.solve(reference.F, b[:13])
        ref = reference.optimum(state)
        x = np.r_[reference.S @ state + reference.T @ ref.u, ref.u]
        if solver=='osqp' and not kw:
            x[0] += .02
        piqp = solver=='piqp'
        info = SimpleNamespace(status='Status.PIQP_SOLVED' if piqp else 'solved',
                               status_val=None if piqp else 1)
        return SimpleNamespace(found=True, x=x, y=ref.equality_dual, z=ref.inequality_dual,
                               extras=dict(info=info))
    return lambda *a:a, solver


class TestOnline(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.plant = Standing()
        cls.reference = Reference()
        cls.api = stub(cls.reference)

    def test_fixed_model_and_costates(self):
        self.reference.check_fixed(self.plant.fixed())
        r = self.reference.optimum(DESIRED)
        self.assertLess(max(r.residuals.values()), 1.e-8)
        self.assertFalse(r.direct_active_set)

    @unittest.skipUnless(importlib.util.find_spec('quadprog'), 'requires quadprog')
    def test_binding_reference(self):
        state = DESIRED.copy()
        state[9] = .4
        ref = self.reference.optimum(state)
        self.assertTrue(ref.direct_active_set)
        self.assertLess(max(ref.residuals.values()), 1.e-8)
        self.assertGreater(float(np.max(ref.inequality_dual)), 0.)

    def test_primal_and_status_rules(self):
        options = ('piqp','osqp','osqp_tight')
        for arm, accepts in zip(options, (True,False,True)):
            row, data, cmd = evaluate(self.plant, DESIRED, arm, self.api)
            self.assertEqual(row['passed'], accepts)
            self.assertEqual(cmd is not None, accepts)
            self.assertTrue(row['found'])
            self.assertEqual(data['x'].shape, (DIM,))
        for found, vector in [(False,data['x']), (True,None), (True,np.ones(12)),
                              (True,np.full(DIM, np.nan))]:
            def broken(*args, **kw):
                return SimpleNamespace(found=found, x=vector)
            row, _, cmd = evaluate(self.plant, DESIRED, 'piqp', (self.api[0],broken))
            self.assertFalse(row['passed'])
            self.assertIsNone(cmd)

    def test_decisions_separate_even_when_forces_match(self):
        calls = []
        def request(arm, t, users, state):
            calls.append((arm,t,users))
            return len(calls)-1, HOVER, t==0
        paths = simulate(self.plant, 0, request)
        for arm in ARMS:
            a, b = (paths[arm][p] for p in PATHS)
            self.assertEqual(a[0]['call'],b[0]['call'])
            self.assertNotEqual(a[0]['accepted'],b[0]['accepted'])
            self.assertTrue(all(u['command']==v['command'] for u,v in zip(a,b)))
            self.assertTrue(all(u['call']!=v['call'] for u,v in zip(a[1:],b[1:])))

    def test_policy_order_and_holds(self):
        observed = []
        def request(arm, t, users, state):
            observed.append((arm,t,users))
            if t==0:
                return len(observed)-1, HOVER+.01, True
            return len(observed)-1, None, False
        paths = simulate(self.plant, 1, request)
        self.assertEqual([arm for arm,_,_ in observed[:3]],list(ARMS[1:]+ARMS[:1]))
        self.assertEqual(observed[6][2], ('deadline',))
        for arm in ARMS:
            np.testing.assert_array_equal(paths[arm]['deadline'][1]['command'], HOVER)
            np.testing.assert_array_equal(paths[arm]['no_deadline'][1]['command'], HOVER+.01)

    @unittest.skipUnless(importlib.util.find_spec('quadprog'), 'requires quadprog')
    def test_full_untimed_and_corruption(self):
        with patch('revision.online.record.perf_counter_ns', side_effect=AssertionError), \
             patch('revision.online.record.sleep', side_effect=AssertionError):
            calls, paths, arrays = collect(self.plant, 2, self.api, False)
        info = untimed_design(2)
        out, rows, pairs = verify(info, calls, paths, arrays, self.reference)
        tracks = {(2,a,p): values for (a,p), values in rows.items()}
        doc, episodes = summary(out, tracks, pairs)
        self.assertEqual(len(episodes), 6)
        self.assertEqual(doc['common_steps'], 31)
        self.assertEqual(doc['requests'], 272)
        self.assertEqual(doc['shared_requests'], 272)
        self.assertEqual(doc['policy_exposures'], 544)
        self.assertEqual(doc['unique_by_arm']['osqp']['primal_fail_after_status'], 32)
        self.assertEqual(doc['policies']['piqp']['deadline']['completed'], 1)
        self.assertIsNone(doc['unique_by_arm']['piqp']['late'])
        json.dumps(doc, allow_nan=False)
        paths['piqp']['deadline'][4]['command'][2] += 1.
        with self.assertRaisesRegex(ValueError, 'delivery mismatch'):
            verify(info, calls, paths, arrays, self.reference)
        arrays['0_b'][0] += .2
        with self.assertRaisesRegex(ValueError, 'initial dynamics constraint'):
            verify(info, calls, paths, arrays, self.reference)


if __name__ == '__main__':
    unittest.main()
