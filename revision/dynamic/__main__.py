"""Run one fresh, CPU-pinned dynamic replay job under the campaign's external idle guard."""
import argparse
import hashlib
import json
import os
from pathlib import Path
import random
import sys
import warnings

import numpy as np
from threadpoolctl import threadpool_info

from supplementary.common import roster
from . import adapters as ad
from .sequence import (ACTIVE_TOL, DT, HALF_CYCLE, NOISE, NSTEP, REF_TOL, SETTINGS,
                       digest, generate, inspect, model, need, rest_after)
from .scoring import score, OBJECTIVE_GATE, PRIMAL_GATE


def write(fn, payload):
    with fn.open('x') as f:
        json.dump(payload, f, allow_nan=False, separators=(',', ':'))
        f.write('\n')


def store_arrays(fn, arrays):
    with fn.open('xb') as f:
        np.savez_compressed(f, **arrays)


def fingerprint(fn):
    with fn.open('rb') as f:
        return hashlib.file_digest(f, 'sha256').hexdigest()


def replay(m, d, refs, form, api, leg, timed, paced=False):
    # Prime a separate instance, then start the recorded path with empty state.
    warmup = ad.Path(m, d, form, api, leg)
    prime, _ = warmup.execute(0, False, timed)
    del warmup
    if paced:
        rest_after(prime['ns'])
    path = ad.Path(m, d, form, api, leg)
    before = path.fingerprint()
    rows = []
    arrays = {}
    for var, n in [('x', path.size), ('z', path.nineq), ('y', path.neq)]:
        arrays[var] = np.full((len(refs), n), np.nan)
    for t, ref in enumerate(refs):
        row, result = path.execute(t, ref['switch'], timed)
        if row['success']:
            for var in arrays:
                arrays[var][t] = getattr(result, var)
        rows.append(row)
        if paced:
            rest_after(row['ns'])
    need(path.fingerprint() == before, f'input modified by {(form, api, leg)}')
    # Post-process the whole leg after recording, outside both the API timer
    # and the cache-sensitive update sequence.
    for t, row in enumerate(rows):
        if row['success']:
            row['metrics'] = score(m, d, refs[t], t, form, arrays['x'][t],
                                   arrays['z'][t], arrays['y'][t])
    return dict(form=form, api=api, leg=leg, warmup=prime, settings=path.settings,
                input_sha256=before, attempts=rows), arrays


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--out', type=Path, required=True)
    parser.add_argument('--run', type=int, choices=range(3), required=True,
                        help='paired run and trajectory seed')
    parser.add_argument('--horizon', type=int, choices=(10, 20, 30, 40), required=True)
    parser.add_argument('--scenario', choices=tuple(SETTINGS), required=True)
    parser.add_argument('--check-only', action='store_true',
                        help='functional validation only, no timer calls')
    parser.add_argument('--smoke', action='store_true', help='nine steps, never pooled')
    args = parser.parse_args()
    timed = not args.check_only
    policy = os.environ.get('RICO_PACED', '0')
    need(policy in ('0', '1'), 'RICO_PACED must be 0 or 1')
    paced = timed and policy == '1'
    out = args.out
    out.mkdir(parents=True, exist_ok=False)
    warnings.filterwarnings('once', message='OSQP exited with status.*')
    env = roster()
    if timed:
        need(sys.platform.startswith('linux') and len(os.sched_getaffinity(0)) == 1,
             'timed replay requires pinned Linux single-CPU affinity under external guard')
        for lib in threadpool_info():
            if lib['user_api'] == 'blas':
                need(lib['num_threads'] == 1, 'BLAS must be single-threaded')
    steps = 9 if args.smoke else NSTEP
    m = model(args.horizon, args.scenario, args.run)
    before = m.fingerprint()
    d = generate(m, steps, paced=paced)
    refs = inspect(m, d)
    need(m.fingerprint() == before, 'scenario data modified during generation')
    if not args.smoke and args.scenario == 'stress':
        need(any(r['friction'] and r['upper'] for r in refs) and
             any(r['changed'] for r in refs), 'stress failed to exercise active limits')
    if not args.smoke and args.scenario == 'trot':
        need(sum(r['switch'] for r in refs) == 9, 'missing support transition')
    input_sha = digest(*d.values())
    store_arrays(out/'sequence.npz', d)
    write(out/'reference.json', refs)
    schedule = ad.plan(args.scenario)
    order_seed = 100000 + args.run*1000 + args.horizon*10 + list(SETTINGS).index(args.scenario)
    random.Random(order_seed).shuffle(schedule)
    for key in schedule:
        print('dynamic', args.scenario, args.horizon, args.run, *key, flush=True)
        record, vectors = replay(m, d, refs, *key, timed=timed, paced=paced)
        need(m.fingerprint() == before and digest(*d.values()) == input_sha,
             f'mutated model or data after {key}')
        stem = '_'.join(key)
        write(out/(stem+'.json'), record)
        store_arrays(out/(stem+'.npz'), vectors)
    files = {p.name: fingerprint(p) for p in sorted(out.iterdir()) if p.is_file()}
    source = {p.name: fingerprint(p) for p in sorted(Path(__file__).parent.glob('*.py'))}
    for name in ['problems.py', 'warmstart_controlled.py']:
        source[name] = fingerprint(Path(__file__).resolve().parents[2]/name)
    write(out/'manifest.json', dict(schema=1, run=args.run, N=m.N, scenario=m.name,
          timed=timed, smoke=args.smoke, steps=steps, seed=m.seed,
          pacing=dict(enabled=paced, min_ns=500000 if paced else 0,
                      preceding_duration_multiplier=1 if paced else 0,
                      applied_after_reference_steps=paced),
          policy_order=schedule, order_seed=order_seed, model_sha256=before,
          sequence_sha256=input_sha, source=source, files=files,
          versions=env, blas=[dict(api=v['internal_api'], threads=v['num_threads'],
                                    version=v['version']) for v in threadpool_info()
                             if v['user_api'] == 'blas'],
          configuration=dict(daqp='defaults', proxqp=ad.PROX, osqp=ad.OSQP,
                             dt=DT, half_cycle=HALF_CYCLE, sigma=NOISE,
                             bounds=SETTINGS[m.name], active_N=ACTIVE_TOL,
                             objective_gate=OBJECTIVE_GATE, primal_gate=PRIMAL_GATE,
                             reference_KKT_gate=REF_TOL, reference='quadprog reduced + KKT')))
    print('dynamic complete', len(schedule)*steps, 'recorded entries', flush=True)


if __name__ == '__main__':
    main()
