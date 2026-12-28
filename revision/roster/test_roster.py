"""Untimed checks of scheduling, input conversion and wrapper dispatch."""
import ctypes as ct
from contextlib import redirect_stdout
from hashlib import sha256
import io
import itertools
import json
from types import SimpleNamespace
import unittest
from unittest.mock import patch
import warnings

import numpy as np

from . import adapters, record
from .design import (CHECK_HORIZONS, DENSE_PLUGINS, FORMS, HORIZONS, KEYS,
                     PATHS, REPEATS, WARMUP, dense, fingerprint, problem, schedule)


class DesignTests(unittest.TestCase):
    def test_balanced_reproducible_order(self):
        self.assertEqual(len(PATHS), 27)
        self.assertEqual(len({name for _,name in PATHS}), 16)
        self.assertEqual(len(set(PATHS)), 27)
        orders = set()
        for seed in range(3):
            tasks = schedule(seed)
            self.assertEqual(tasks, schedule(seed))
            self.assertEqual(len(tasks), 19*7*27)
            blocks = [(key,list(block)) for key,block in itertools.groupby(tasks, lambda t:t[:2])]
            self.assertEqual(len(blocks), 19*7)
            self.assertEqual({key for key,_ in blocks}, set(itertools.product(
                HORIZONS,range(-WARMUP,REPEATS))))
            for _,block in blocks:
                self.assertCountEqual([t[2:] for t in block], PATHS)
            orders.add(tuple(key[0] for key,_ in blocks if key[1]==0))
        self.assertEqual(len(orders), 3)
        self.assertRaises(ValueError, schedule, 3)

    def test_stage_extraction_and_canonical_values(self):
        for N in HORIZONS:
            sparse = problem(N, 0, 'sparse')
            adapters.check_blocks(sparse)
            for key in ('P','A','G'):
                v = sparse[key]
                self.assertTrue(v.has_canonical_format)
                self.assertFalse(any(a.flags.writeable for a in (v.data, v.indices, v.indptr)))
            reduced = problem(N, 0, 'condensed')
            self.assertFalse(reduced['P'].flags.writeable)
            np.testing.assert_array_equal(sparse['h'], reduced['h'])
            np.testing.assert_array_equal(sparse['G'][:,13*N:].toarray(), reduced['G'])
            for p in (sparse, reduced):
                as_dense = {k:dense(a) for k,a in p.items() if a is not None}
                self.assertEqual(fingerprint(p), fingerprint(as_dense))

    def test_stage_mapping_rejects_changes(self):
        p = problem(10, 2, 'sparse')
        for key,i,j in [('A',0,13), ('A',0,0), ('G',0,0), ('G',0,13*10+12), ('P',0,1)]:
            changed = p[key].tolil()
            changed[i,j] = -1.
            with self.subTest(key=key, i=i, j=j), self.assertRaises(ValueError):
                adapters.ocp_blocks({**p, key:changed.tocsc()})

    def test_swift_buffers_until_copy(self):
        p = problem(8, 1, 'sparse')
        expected = []
        for key in ('P','A','G'):
            m = p[key]
            expected.extend([(ct.c_int64,m.indptr),(ct.c_int64,m.indices),(ct.c_double,m.data)])
        expected.extend((ct.c_double,p[k]) for k in ('q','h','b'))

        def setup(lib,args):
            self.assertEqual(args[:3], [25*8,24*8,13*8])
            self.assertEqual(len(args), 3+len(expected))

            def read(token):
                self.assertEqual(token, 'called')
                for pointer,(scalar,v) in zip(args[3:],expected):
                    array = (scalar*len(v)).from_address(pointer)
                    np.testing.assert_array_equal(np.ctypeslib.as_array(array), v)
                return 'copied'
            return lambda:'called', read

        with patch.object(adapters.original, 'swift_setup', setup):
            self.assertEqual(adapters.solve_swift(None, p), 'copied')


class DispatchTests(unittest.TestCase):
    def test_untimed_calls_and_failure_retention(self):
        p = problem(10, 2, 'condensed')
        original = fingerprint(p)
        candidate = p['q'].copy()
        candidate[0] = np.nan

        def reject(args,solver):
            args[1][0] += 1.
            warnings.warn('test warning')
            return SimpleNamespace(found=False, x=candidate,
                                   extras=dict(info=SimpleNamespace(status='rejected',iter=12)))

        with patch.object(record,'perf_counter_ns',side_effect=AssertionError), \
             patch.object(record,'sleep',side_effect=AssertionError):
            row,x = record.attempt((lambda *v:v,reject), p, 'test', False)
        self.assertFalse(row['found'] or row['finite'] or row['input_unchanged'])
        self.assertEqual((row['status'],row['iterations']), ('rejected',12))
        self.assertEqual(row['warnings'], ['UserWarning: test warning'])
        self.assertEqual(row['vector'], sha256(x.tobytes()).hexdigest())
        self.assertFalse(np.shares_memory(candidate,x))
        self.assertEqual(fingerprint(p), original)
        self.assertTrue(all(row[k] is None for k in ('start_ns','end_ns','ns','rest_ns','error')))
        self.assertEqual(record.extract(SimpleNamespace(found=True,extras={
            'iterations':np.array([7,1])})), (True,None,7))
        self.assertEqual(record.extract(SimpleNamespace(found=False,extras={
            'exitFlag':-2,'iter':20})), (False,'-2',20))
        json.dumps(row,allow_nan=False)

    def test_all_preflight_failures_preserved_without_clock(self):
        def fail(*args, **kwargs):
            raise ValueError('expected error')

        with patch.object(record,'perf_counter_ns',side_effect=AssertionError), \
             patch.object(record,'sleep',side_effect=AssertionError), redirect_stdout(io.StringIO()):
            rows,inputs,arrays,vectors = record.collect(0, True, (lambda *v:v,fail))
        self.assertEqual(len(rows), 54)
        self.assertEqual([r['id'] for r in rows], list(range(54)))
        self.assertEqual([(r['N'],r['repeat'],r['form'],r['solver']) for r in rows],
                         schedule(0,True))
        self.assertFalse(vectors)
        self.assertTrue(all(r['error']=='ValueError: expected error' and not r['unsupported']
                            and r['ns'] is None and r['input_unchanged'] for r in rows))
        self.assertEqual(len(arrays), 2*(4+6))
        for N,form in itertools.product(CHECK_HORIZONS,FORMS):
            p = {k:arrays.get(f'{N}_{form}_{k}') for k in KEYS}
            self.assertEqual(fingerprint(p), inputs[str(N)][form])

    def test_real_dispatch_with_stubbed_extensions_and_restore(self):
        from qpsolvers.solvers import solve_function, available_solvers, dense_solvers, sparse_solvers

        lists = (available_solvers,dense_solvers,sparse_solvers)
        before = (solve_function.copy(), *(lst.copy() for lst in lists))
        calls = []

        def dense_stub(name,P,q,G,h):
            calls.append(name)
            return None, False, name, None

        def hp_stub(blocks,mode):
            self.assertEqual((len(blocks),mode), (11,'balance'))
            return lambda:None, lambda result:(False,'hpipm_balance',0,None)

        with self.assertRaisesRegex(RuntimeError, 'intentional exit'), \
             patch.object(adapters.original,'hp_stage',hp_stub), \
             patch.object(adapters,'solve_swift',return_value=(False,'qpswift',0,None)), \
             adapters.registered(dense_stub, None) as api:
            for form,name in PATHS:
                if name in before[0]:
                    self.assertIs(solve_function[name], before[0][name])
                    continue
                row,x = record.attempt(api,problem(10,0,form),name,False)
                expected = 'qpOASES' if name=='qpoases_mpc' else name
                self.assertIsNone(row['error'])
                self.assertEqual(row['status'], expected)
                self.assertFalse(row['found'])
                self.assertIsNone(x)
            self.assertEqual(calls,[('qpOASES' if k=='qpoases_mpc' else k)
                                    for k in DENSE_PLUGINS])
            row,x = record.attempt(api, problem(10,0,'sparse'),'quadprog',False)
            self.assertTrue(row['unsupported'])
            self.assertEqual(row['error'], 'ProblemError: problem has sparse matrices')
            self.assertIsNone(x)
            raise RuntimeError('intentional exit')
        self.assertEqual(before, (solve_function,*lists))


if __name__=='__main__':
    unittest.main()
