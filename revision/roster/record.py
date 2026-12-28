"""Collect fresh solve_problem calls without discarding unsupported or failed attempts."""
from collections import Counter
from hashlib import sha256
from importlib import import_module
from itertools import groupby
import json
from pathlib import Path
from tempfile import TemporaryDirectory
from time import perf_counter_ns, sleep, time_ns
import warnings

import numpy as np
from scipy import sparse as sp
from threadpoolctl import threadpool_info

from supplementary.common import roster
from supplementary.structured_solvers.adapters import native_build
from . import bridge
from .adapters import check_blocks, registered
from .design import (CHECK_HORIZONS, FORMS, HORIZONS, KEYS, MIN_REST_NS, ORDER_SEED, PATHS,
                     REPEATS, WARMUP, dense, fingerprint, need, problem, schedule, sha, sources)


def dump(path, obj):
    with path.open('x') as f:
        json.dump(obj,f,allow_nan=False,separators=(',',':'))
        f.write('\n')


def archive(path, entries):
    with path.open('xb') as f:
        np.savez_compressed(f,**entries)


def unchanged(a, b):
    if a is None:
        return b is None
    if sp.issparse(a):
        return (sp.isspmatrix_csc(b) and a.shape==b.shape and
                all(np.array_equal(getattr(a,k), getattr(b,k)) for k in ('indices','indptr','data')))
    return np.array_equal(a,b)


def extract(solution):
    extra = getattr(solution, 'extras', None) or {}
    info = extra.get('info')
    status = extra.get('status', extra.get('exitFlag', getattr(info,'status',None)))
    it = extra.get('iterations', extra.get('iter', getattr(info,'iter',None)))
    if isinstance(it, (tuple,list,np.ndarray)):
        # quadprog exposes (total iterations, dropped constraints).
        it = np.asarray(it).ravel()[0] if np.size(it) else None
    return (bool(solution.found), None if status is None else str(status),
            int(it) if isinstance(it, (int,np.integer)) else None)


def attempt(api, p, solver, timed):
    """Prepare private copies first. Charge Problem construction through the primal copy."""
    Problem, solve_problem = api
    args = [None if p[k] is None else p[k].copy() for k in KEYS]
    vector = status = iters = error = None
    found = unsupported = False
    with warnings.catch_warnings(record=True) as captured:
        warnings.simplefilter('always')
        if timed:
            start = perf_counter_ns()
        try:
            result = solve_problem(Problem(*args), solver=solver)
            found, status, iters = extract(result)
            if result.x is not None:
                vector = np.array(result.x, dtype='<f8', order='C', copy=True)
        except Exception as exc:
            error = f'{type(exc).__name__}: {exc}'
            unsupported = (type(exc).__name__=='ProblemError' and
                           str(exc)=='problem has sparse matrices')
        if timed:
            end = perf_counter_ns()
            ns = end-start
            need(ns > 0, 'nonpositive duration')
            rest = max(MIN_REST_NS, ns)
            sleep(rest*1.e-9)
        else:
            start = end = ns = rest = None
    valid = (vector is not None and vector.shape==p['q'].shape and bool(np.isfinite(vector).all()))
    row = dict(ns=ns,start_ns=start,end_ns=end,rest_ns=rest,found=found,status=status,
               iterations=iters,error=error,unsupported=unsupported,
               vector=sha256(vector.tobytes()).hexdigest() if vector is not None else None,
               finite=valid,input_unchanged=all(unchanged(p[k],v) for k,v in zip(KEYS,args)),
               warnings=[f'{w.category.__name__}: {w.message}' for w in captured])
    return row, vector


def collect(run, check_only, api):
    calls, inputs, arrays, vectors = [], {}, {}, {}
    for N, block in groupby(schedule(run, check_only), key=lambda v:v[0]):
        models = {form:problem(N,run,form) for form in FORMS}
        check_blocks(models['sparse'])
        fingerprints = inputs[str(N)] = {}
        for form,p in models.items():
            fingerprints[form] = fingerprint(p)
            for k,a in p.items():
                if a is not None:
                    arrays[f'{N}_{form}_{k}'] = dense(a)
        for _,repeat,form,solver in block:
            row, vector = attempt(api,models[form],solver,not check_only)
            calls.append(dict(id=len(calls),N=N,seed=run,repeat=repeat,form=form,solver=solver,**row))
            if vector is not None:
                key = row['vector']
                previous = vectors.setdefault(key,vector)
                need(previous.shape==vector.shape and previous.tobytes()==vector.tobytes(),
                     'vector key collision')
        need(all(fingerprint(p)==fingerprints[f] for f,p in models.items()),
             'canonical input mutation')
        print('finished N', N, 'cumulative calls', len(calls), flush=True)
    return calls, inputs, arrays, vectors


def wrapper_sources():
    """Identify the actual dispatch code and each originally registered wrapper."""
    from qpsolvers.solvers import solve_function
    modules = ['qpsolvers.solve_problem','qpsolvers.problem','qpsolvers.solvers']
    modules += [fn.__module__ for fn in solve_function.values()]
    return {module:sha(Path(import_module(module).__file__)) for module in modules}


def record(run, check_only, out):
    out.mkdir(exist_ok=False)
    identity = bridge.prepare()
    with TemporaryDirectory(prefix='roster-swift-') as tmp:
        swift, structured = native_build(Path(tmp))
        wrappers = wrapper_sources()
        with registered(bridge.solve, swift) as api:
            environment = roster()
            need(environment['versions']['qpsolvers']=='4.13.0', 'requires qpsolvers 4.13.0')
            blas = [dict(api=v['internal_api'], threads=v['num_threads'], version=v['version'])
                    for v in threadpool_info() if v['user_api']=='blas']
            if not check_only:
                need(environment['platform']=='Linux' and len(environment['affinity'])==1,
                     'run through the external Linux guard')
                need(blas and all(b['threads']==1 for b in blas),'single-threaded BLAS required')
            design = dict(schema=1,run=run,seed=run,timed=not check_only,check_only=check_only,
                          horizons=CHECK_HORIZONS if check_only else HORIZONS,
                          warmup=0 if check_only else WARMUP,repeats=1 if check_only else REPEATS,
                          paths=PATHS,order_seed=ORDER_SEED+run,environment=environment,
                          source=sources(),blas=blas,bridge=identity,structured=structured,
                          wrapper_sources=wrappers,min_rest_ns=None if check_only else MIN_REST_NS,
                          started_unix_ns=None if check_only else time_ns())
            calls, inputs, arrays, vectors = collect(run,check_only,api)
            design.update(ended_unix_ns=None if check_only else time_ns(), inputs=inputs)
    dump(out/'design.json',design)
    dump(out/'calls.json',calls)
    archive(out/'arrays.npz',arrays)
    archive(out/'vectors.npz',vectors)
    dump(out/'receipt.json',{k:sha(out/k) for k in
                              ('arrays.npz','vectors.npz','design.json','calls.json')})
    print('functional only' if check_only else 'recorded', len(calls), 'including warmups')
    print('unsupported',sum(r['unsupported'] for r in calls),
          'private copy mutations', sum(not r['input_unchanged'] for r in calls))
    print('exception counts',dict(Counter((r['form'], r['solver'], r['error'])
                                         for r in calls if r['error'])))
    if check_only:
        for r in calls:
            print(r['N'], r['form'], r['solver'], r['found'], r['status'],
                  r['finite'], r['error'])
