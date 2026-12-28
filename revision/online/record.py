"""Collect fresh sparse MPC calls inside the standing simulation."""
import hashlib
import json
from pathlib import Path
from time import perf_counter_ns, sleep, time_ns
import warnings

import numpy as np
from scipy import sparse
from threadpoolctl import threadpool_info

import problems
from supplementary.common import roster
from revision.closed_loop.model import (ANGLE_LIMIT, DESIRED, DT, HOVER, INERTIA,
                                        MASS, STEPS, force_series, perturbations)

N = 40
DIM = 25*N
BUDGET_NS = 30_000_000
MIN_REST_NS = 2_000_000
PRIMAL_LIMIT = 1.e-7
CONFIG = {
    'piqp': ('piqp', {}),
    'osqp': ('osqp', {}),
    'osqp_tight': ('osqp', dict(eps_abs=1.e-9, eps_rel=1.e-9, max_iter=100000)),
}
ARMS = tuple(CONFIG)
PATHS = ('deadline', 'no_deadline')


def need(condition, detail):
    if not condition:
        raise ValueError(detail)


def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def sources():
    root = Path(__file__).resolve().parents[2]
    return {k: sha(root/k) for k in ('revision/online/__main__.py', 'revision/online/record.py',
             'revision/closed_loop/model.py', 'problems.py', 'supplementary/common.py')}


def dump(path, data):
    with path.open('x') as f:
        json.dump(data, f, allow_nan=False, separators=(',', ':'))
        f.write('\n')


class Standing:
    """Fixed sparse matrices, linear term and initial condition for the current tick."""
    def __init__(self):
        prob = problems.srbd_mpc(horizon=N, dt=DT, form='sparse')
        self.P, self.A, self.G = (sparse.csc_matrix(prob[key]) for key in ('P','A','G'))
        for x in (self.P, self.A, self.G):
            x.sum_duplicates()
            x.eliminate_zeros()
            x.sort_indices()
        self.h = prob['h']
        feet = np.array([[.19,.11,-.30], [.19,-.11,-.30], [-.19,.11,-.30], [-.19,-.11,-.30]])
        self.F, self.B = problems._srbd_matrices(MASS, INERTIA, feet, DT)
        self.q = -(self.P @ np.r_[np.tile(DESIRED, N), np.zeros(12*N)])
        self.push = perturbations()

    def fixed(self):
        data = dict(F=self.F, B=self.B, q=self.q, h=self.h, forces=force_series(),
                    increments=self.push)
        for k in ('P','A','G'):
            mat = getattr(self, k)
            for tag in ('data','indices','indptr'):
                data[k+'_'+tag] = getattr(mat, tag)
        return data


def vectors(solution):
    result = {}
    for name in ('x','y','z'):
        value = getattr(solution, name, None)
        if value is not None:
            result[name] = np.array(value, dtype=float, copy=True)
    return result


def evaluate(model, state, arm, api):
    """Only this function lies inside the request timer."""
    Problem, solve_problem = api
    solver, options = CONFIG[arm]
    # The standing reference is fixed. Only the first dynamics RHS varies.
    q = model.q.copy()
    b = np.zeros(13*N)
    b[:13] = model.F @ state
    sol, error = None, None
    try:
        problem = Problem(model.P, q, model.G, model.h, model.A, b)
        sol = solve_problem(problem, solver=solver, **options)
    except Exception as exc:
        error = f'{type(exc).__name__}: {exc}'
    info = (getattr(sol, 'extras', None) or {}).get('info')
    def number(field):
        value = getattr(info, field, None)
        return int(value) if value is not None else None
    found = bool(getattr(sol, 'found', False))
    data = vectors(sol)
    data.update(q=q, b=b)
    x = data.get('x')
    valid = x is not None and x.shape == (DIM,) and bool(np.isfinite(x).all())
    eq, ineq, relative = None, None, None
    if valid:
        eq0 = float(np.max(abs(model.A @ x-b)))
        ineq0 = float(np.max(np.maximum(model.G @ x-model.h, 0.)))
        if np.isfinite(eq0) and np.isfinite(ineq0):
            eq, ineq = eq0, ineq0
            relative = max(eq/max(1., float(np.max(abs(b)))),
                           ineq/max(1., float(np.max(abs(model.h)))))
    passed = found and relative is not None and relative <= PRIMAL_LIMIT
    command = x[13*N:13*N+12].copy() if passed else None
    row = dict(found=found, status=str(getattr(info, 'status', None)), error=error,
               status_val=number('status_val'), iterations=number('iter'),
               rho_updates=number('rho_updates'), finite_primal=valid,
               eq=eq, ineq_N=ineq, relative_primal=relative, passed=passed)
    return row, data, command


def deliver(model, path, t, cid, command, late, track):
    """Apply one first block or keep the previously delivered command."""
    accept = command is not None and (path == 'no_deadline' or not late)
    x, prev, last = track
    applied = command if accept else prev
    if accept:
        last = t
    nxt = model.F @ x + model.B @ applied + model.push[t]
    need(np.isfinite(nxt).all(), 'nonfinite simulated state')
    stop = bool(np.max(np.abs(nxt[:3])) > ANGLE_LIMIT)
    row = dict(t=t, call=cid, accepted=accept, last_accepted=last,
               command=applied.tolist(), state_after=nxt.tolist(), marker=stop)
    return row, None if stop else (nxt, applied, last)


def simulate(model, run, request):
    """Use one real call while both policies have an identical history."""
    order = ARMS[run:] + ARMS[:run]
    paths = {arm: {path: [] for path in PATHS} for arm in order}
    track = {(arm,path): (DESIRED.copy(), HOVER.copy(), -1)
             for arm in order for path in PATHS}
    split = {arm: False for arm in order}
    for arm in order:
        request(arm, -1, (), DESIRED.copy())
    for t in range(STEPS):
        for arm in order:
            if split[arm]:
                which = PATHS if (t+run)%2 == 0 else PATHS[::-1]
                groups = [(p,) for p in which if track[arm,p] is not None]
            else:
                groups = [PATHS] if track[arm,PATHS[0]] is not None else []
            for recipients in groups:
                now = track[arm,recipients[0]][0]
                cid, command, late = request(arm, t, recipients, now)
                if len(recipients) == 2 and late and command is not None:
                    # Split on policy decisions even if the applied vectors coincide.
                    split[arm] = True
                for path in recipients:
                    row, track[arm,path] = deliver(model, path, t, cid, command,
                                                   late, track[arm,path])
                    paths[arm][path].append(row)
    return paths


def collect(model, run, api, timed):
    calls = []
    arrays = {k: v.copy() for k, v in model.fixed().items()}

    def request(arm, t, recipients, state):
        cid = len(calls)
        if timed:
            start = perf_counter_ns()
        row, data, command = evaluate(model, state, arm, api)
        if timed:
            end = perf_counter_ns()
            elapsed = end-start
            need(elapsed > 0, 'nonpositive measured duration')
            late = elapsed > BUDGET_NS
            rest = max(MIN_REST_NS, elapsed)
            sleep(rest*1.e-9)
        else:
            start = end = elapsed = rest = late = None
        row.update(id=cid, arm=arm, t=t, recipients=list(recipients),
                   start_ns=start, end_ns=end, ns=elapsed, late=late, rest_ns=rest)
        data['state'] = state.copy()
        arrays.update({f'{cid}_{key}': x for key,x in data.items()})
        calls.append(row)
        return cid, command, late

    with warnings.catch_warnings():
        warnings.filterwarnings('ignore', message='OSQP exited with status.*', category=UserWarning)
        paths = simulate(model, run, request)
    need(all(np.array_equal(arrays[k], v) for k,v in model.fixed().items()),
         'fixed sparse matrices or target changed')
    return calls, paths, arrays


def record(run, timed, out):
    from qpsolvers import Problem, solve_problem, available_solvers
    need({'osqp', 'piqp'} <= set(available_solvers), 'missing solver')
    out.mkdir(exist_ok=False)
    model = Standing()
    environment = roster()
    blas = [dict(api=x['internal_api'], version=x['version'], threads=x['num_threads'])
            for x in threadpool_info() if x['user_api']=='blas']
    if timed:
        need(environment['platform']=='Linux' and len(environment['affinity'])==1,
             'use the single-CPU Linux guard')
        need(blas and all(x['threads']==1 for x in blas), 'expected one BLAS thread')
    design = dict(schema=1, run=run, order=ARMS[run:]+ARMS[:run], commands=CONFIG,
                  N=N, dt=DT, steps=STEPS, angle_limit_rad=ANGLE_LIMIT,
                  primal_limit=PRIMAL_LIMIT, budget_ns=BUDGET_NS,
                  timed=timed, min_rest_ns=MIN_REST_NS if timed else None,
                  environment=environment, blas=blas, source=sources(),
                  started_unix_ns=time_ns() if timed else None)
    calls, paths, data = collect(model, run, (Problem, solve_problem), timed)
    design['ended_unix_ns'] = time_ns() if timed else None
    dump(out/'design.json', design)
    dump(out/'calls.json', calls)
    dump(out/'paths.json', paths)
    with (out/'vectors.npz').open('xb') as f:
        np.savez_compressed(f, **data)
    dump(out/'receipt.json', {name: sha(out/name) for name in
                              ('design.json','calls.json','paths.json','vectors.npz')})
    print('recorded' if timed else 'functional check', run, len(calls)-3,
          'unique measured-path requests, excluding 3 priming requests')
    for arm in ARMS:
        chosen = [c for c in calls if c['arm']==arm and c['t'] >= 0]
        print(arm, 'passed', sum(c['passed'] for c in chosen), '/', len(chosen),
              'over budget', sum(bool(c['late']) for c in chosen) if timed else None,
              'status', sorted(set(c['status'] for c in chosen)))
