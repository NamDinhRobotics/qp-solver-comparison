"""Run one CPU-pinned validation block on an idle Linux host."""
import argparse
from hashlib import sha256
from importlib import metadata
import json
import os
from pathlib import Path
import platform
from random import Random
from time import perf_counter_ns

import numpy as np
import problems
from .adapters import factories, native_build, SOLVERS, SOURCE
from .validate import check, digest, reference, FEAS, COST, REFERENCE_TOL


def keep(vectors, x):
    x = np.asarray(x, dtype='<f8')
    key = sha256(x.tobytes()).hexdigest()
    vectors.setdefault(key, x.copy())
    return key


def attempt(make, p, n, ref, vectors):
    row = {'ok':False, 'passed':False, 'eligible':False, 'status':'exception'}
    try:
        start = perf_counter_ns()
        solve, extract = make()
        ready = perf_counter_ns()
        result = solve()
        end = perf_counter_ns()
        ok, status, iters, x = extract(result)
        stop = perf_counter_ns()
        row.update(ok=bool(ok), status=status, iterations=iters,
                   cold_ms=(stop-start)/1e6, solve_ms=(end-ready)/1e6,
                   setup_ms=(ready-start)/1e6, read_ms=(stop-end)/1e6)
        if x is not None and x.shape == ref.shape and np.isfinite(x).all():
            row['vector'] = keep(vectors, x)
        row.update(check(p, x, ref, n))
        row['eligible'] = bool(ok and row['passed'])
    except Exception as e:
        row.update(error=type(e).__name__ + ': ' + str(e)[:250])
    return row


def run(out, run_id, smoke):
    out.mkdir(parents=True, exist_ok=False)
    lib, build = native_build(out)
    warm, reps = (1, 2) if smoke else (3, 15)
    seeds, horizons = ([0],[10,0]) if smoke else (list(range(5)), [10,20,30,40,0])
    rng = Random(20018 + run_id)
    order = [(n,s) for s in seeds for n in horizons]
    rng.shuffle(order)
    paths = [SOURCE/f for f in ('__main__.py','adapters.py','validate.py','swift.c')]
    paths.append(Path(problems.__file__))
    report = dict(schema=1, run=run_id, smoke=smoke, warmup=warm, repetitions=reps,
                  seeds=seeds, horizons=horizons, solvers=SOLVERS,
                  scope='fresh solver per attempt, data formats prepared, copied primal and status',
                  host=dict(cpu=sorted(os.sched_getaffinity(0)),machine=platform.machine(),
                            kernel=platform.release(), python=platform.python_version()),
                  packages={k:metadata.version(k) for k in ['numpy','scipy','piqp','clarabel']},
                  source_sha256={f.name:sha256(f.read_bytes()).hexdigest() for f in paths},
                  build=build, limits=dict(feas=FEAS,cost=COST,reference=REFERENCE_TOL), cases=[])
    vectors = {}
    for n, seed in order:
        p = problems.srbd_mpc(n,seed=seed) if n else problems.wbc_id(seed=seed)
        fingerprint = digest(p)
        ref, certificate = reference(p)
        config = factories(p, n, lib)
        certificate['vector'] = keep(vectors, ref)
        case = dict(seed=seed, horizon=n, name=p['meta']['name'], data_sha256=fingerprint,
                    reference=certificate, attempts=[])
        for block in range(-warm, reps):
            names = list(SOLVERS)
            rng.shuffle(names)
            for name in names:
                row = attempt(config[name], p, n, ref, vectors)
                case['attempts'].append(dict(solver=name, repeat=block, **row))
        if digest(p) != fingerprint:
            raise RuntimeError('Input mutated during execution')
        report['cases'].append(case)
        print(f"{n=} {seed=} eligible warmup+measured {sum(r['eligible'] for r in case['attempts'])}/{len(case['attempts'])}", flush=True)
    with (out/'vectors.npz').open('xb') as f:
        np.savez_compressed(f, **vectors)
    report['vectors_sha256'] = sha256((out/'vectors.npz').read_bytes()).hexdigest()
    with (out/'records.json').open('x') as f:
        json.dump(report, f, allow_nan=False, indent=1)


if __name__ == '__main__':
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument('--out', type=Path, required=True)
    ap.add_argument('--run', type=int, required=True)
    ap.add_argument('--smoke', action='store_true')
    args = ap.parse_args()
    run(args.out, args.run, args.smoke)
