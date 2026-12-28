"""Measure actual solve, detection and at most one same-input cold retry."""
import os
import sys
from time import perf_counter_ns

import numpy as np

from revision.dynamic.audit import checksum
from revision.dynamic.sequence import (NSTEP, digest, generate, infnorm, inspect, model,
                                       need, rest_after)
from revision.dynamic.scoring import PRIMAL_GATE
from supplementary.common import roster, save

from .protocol import (CONFIG, FRESH, HORIZONS, PROX, RETAIN, SOLVED, arm_order,
                       case_name, schedule, sources)


def gate(m, d, t, sparse, raw, status):
    """Online information only. No reference, active set or future signal."""
    sizes = dict(x=(25 if sparse else 12)*m.N, y=13*m.N if sparse else 0, z=24*m.N)
    if status != SOLVED:
        return 'status', None
    if any(raw[k].shape != (n,) for k, n in sizes.items()):
        return 'shape', None
    if not all(np.isfinite(a).all() for a in raw.values()):
        return 'nonfinite', None
    x, h = raw['x'], d['h'][t]
    eq = infnorm(m.sparse_A @ x - d['b'][t]) if sparse else 0.
    residual = m.G @ x[-12*m.N:] - h
    if not np.isfinite(eq) or not np.isfinite(residual).all():
        return 'nonfinite', None
    vi = float(max(0., np.max(residual)))
    value = max(vi/max(1., infnorm(h)), eq/max(1., infnorm(d['b'][t])))
    return ('pass' if value <= PRIMAL_GATE else 'primal'), value


def attempt(path, m, d, t, switch, timed, warm_mode):
    # Copy the three returned arrays before discarding any ProxQP workspace.
    # In particular, an infeasibility direction is never treated as a solution.
    if timed:
        begin = perf_counter_ns()
    path.prepare(t, switch)
    entry = dict(setup=path.fresh, status=None, iterations=None, mode=None,
                 error=None, primal=None, reason=None)
    if timed:
        start = perf_counter_ns()
    try:
        result = path.solve()
    except Exception as exc:
        if timed:
            stop = perf_counter_ns()
        entry.update(error=f'{type(exc).__name__}: {exc}', reason='exception')
        vectors = {}
    else:
        if timed:
            stop = perf_counter_ns()
        ans = path.extract(result)  # Also verifies every requested ProxQP setting.
        need(path.mode == (RETAIN if path.leg == 'warm' and not path.fresh else FRESH),
             'unexpected initial guess')
        vectors = {k: np.array(getattr(ans, k), dtype=np.float64, copy=True)
                   for k in ('x', 'y', 'z')}
        why, value = gate(m, d, t, path.sparse, vectors, ans.status)
        entry.update(status=ans.status, iterations=ans.iters, mode=path.mode,
                     primal=value, reason=why)
        del ans, result
    if entry['reason'] == 'pass':
        if path.fresh and path.leg == 'warm':
            path.backend.settings.initial_guess = warm_mode
    else:
        path.backend = path.prev = None
    if timed:
        end = perf_counter_ns()
        entry['ns'] = dict(prepare=start-begin, api=stop-start, check=end-stop)
    else:
        entry['ns'] = None
    return entry, vectors


def group(path, m, d, t, switch, timed, warm_mode):
    """A single contiguous timer includes every attempt, decision and reset."""
    if timed:
        start = perf_counter_ns()
    calls = []
    arrays = []
    for i in range(2):
        row, vectors = attempt(path, m, d, t, switch, timed, warm_mode)
        calls.append(row)
        arrays.append(vectors)
        if row['reason'] == 'pass':
            break
    accepted = calls[-1]['reason'] == 'pass'
    elapsed = perf_counter_ns() - start if timed else None
    return dict(t=t, attempts=calls, accepted=accepted, total_ns=elapsed), arrays


def replay(ad, m, d, refs, form, leg, timed):
    warm_mode = ad.proxsuite.proxqp.InitialGuess.WARM_START_WITH_PREVIOUS_RESULT
    raw, rows = {}, []
    path = None
    for idx in range(-1, len(refs)):
        t = max(0, idx)
        if idx <= 0:  # A disposable warm-up, then a new path on the first real input.
            path = ad.Path(m, d, form, 'proxqp', leg)
            if idx == -1:
                before = path.fingerprint()
            need(path.fingerprint() == before, 'input differs after warm-up')
        row, vs = group(path, m, d, t, refs[t]['switch'], timed, warm_mode)
        if timed:
            rest_after(row['total_ns'])
        for j, arrays in enumerate(vs):
            for k, value in arrays.items():
                raw[f'{idx}_{j}_{k}'] = value
        if idx == -1:
            prime = row
            need(path.fingerprint() == before, 'warm-up modified input')
        else:
            rows.append(row)
    need(path.fingerprint() == before, 'replay modified input')
    return dict(form=form, leg=leg, input_sha256=before,
                warmup=prime, steps=rows), raw


def pack(path, data):
    with path.open('xb') as handle:
        np.savez_compressed(handle, **data)


def collect(out, run, horizons, timed, smoke):
    from revision.dynamic import adapters as ad
    from threadpoolctl import threadpool_info

    need(ad.PROX == PROX and set(horizons) <= set(HORIZONS), 'configuration drift')
    need(not (timed and smoke), 'smoke checks cannot be timed')
    env = roster()
    blas = [dict(api=v['internal_api'], threads=v['num_threads'], version=v['version'])
            for v in threadpool_info() if v['user_api'] == 'blas']
    if timed:
        need(sys.platform.startswith('linux') and env['affinity'] == [12] and
             os.environ.get('RICO_PACED') == '1' and blas and
             all(lib['threads'] == 1 for lib in blas), 'requires paced, single-thread CPU 12')
        need((out.parent/'begin.json').is_file() and (out.parent/'load.csv').is_file(),
             'use revision.guard to collect timed data')
    out.mkdir(parents=True, exist_ok=False)
    identity = sources()
    steps = 9 if smoke else NSTEP
    manifests = {}
    for scenario, n in schedule(run, horizons):
        name = case_name(run, scenario, n)
        here = out/name
        here.mkdir()
        m = model(n, scenario, run)
        before = m.fingerprint()
        d = generate(m, steps, paced=timed)
        sha = digest(*d.values())
        refs = inspect(m, d)
        pack(here/'sequence.npz', d)
        save(here/'reference.json', refs)
        order = arm_order(run, scenario, n)
        for form, leg in order:
            print('recovery', name, form, leg, flush=True)
            arm, raw = replay(ad, m, d, refs, form, leg, timed)
            need(before == m.fingerprint() and sha == digest(*d.values()), 'mutated input')
            save(here/f'{form}_{leg}.json', arm)
            pack(here/f'{form}_{leg}.npz', raw)
        files = {p.name: checksum(p) for p in sorted(here.iterdir())}
        save(here/'case.json', dict(scenario=scenario, N=n, seed=run, order=order, files=files,
                                    model_sha256=before, sequence_sha256=sha))
        manifests[name] = checksum(here/'case.json')
    need(sources() == identity, 'source changed during recording')
    save(out/'recovery.json', dict(schema=1, run=run, timed=timed, smoke=smoke, steps=steps,
          horizons=sorted(horizons), configuration=CONFIG, versions=env, blas=blas,
          pacing=dict(enabled=timed, multiplier=int(timed), minimum_ns=500000 if timed else 0),
          source=identity, cases=manifests))
    print('recovery complete', len(manifests), 'cases', flush=True)
