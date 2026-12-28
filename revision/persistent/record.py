"""Native sparse OSQP feedback. The plant and admission test are shared unchanged."""
from collections import namedtuple
import inspect
import os
from pathlib import Path
from time import perf_counter_ns, sleep, time_ns
from types import SimpleNamespace

import numpy as np
from scipy import sparse
from threadpoolctl import threadpool_info

from revision.closed_loop.model import ANGLE_LIMIT, DESIRED, DT, HOVER, PULSES, STEPS
from revision.online.record import (Standing, N, BUDGET_NS, MIN_REST_NS, PRIMAL_LIMIT,
                                    deliver, dump, evaluate, need, sha)
from supplementary.common import roster

ARMS = ('fresh', 'reset', 'retained')
OPTIONS = dict(verbose=False, eps_abs=1.e-8, eps_rel=1.e-8, check_termination=25,
               adaptive_rho_interval=25, max_iter=6000)
CONFIG = {arm: dict(OPTIONS, warm_starting=arm != 'reset') for arm in ARMS}
STATIC = 'CSC [G; A], lower [-inf; b], upper [h; b]'
INPUT = namedtuple('Input', 'P q G h A b')
ROOT = Path(__file__).resolve().parents[2]


def sources():
    return {k: sha(ROOT/k) for k in (
        'revision/persistent/__main__.py', 'revision/persistent/record.py',
        'revision/online/record.py', 'revision/closed_loop/model.py',
        'revision/dynamic/adapters.py', 'problems.py', 'supplementary/common.py',
        'warmstart_controlled.py')}


def snapshot(settings):
    if settings is None:
        return None
    values = {}
    for k in dir(settings):
        if k.startswith('_'):
            continue
        x = getattr(settings, k)
        if not callable(x):
            values[k] = x if isinstance(x, (str, float, int, bool)) else str(x)
    return values


class Native:
    """Thin callback for the existing online.evaluate gate and copying routine."""
    def __init__(self, arm, matrix, factory):
        self.arm, self.matrix, self.factory = arm, matrix, factory
        self.solver = self.prior = self.settings = None

    def solve(self, problem, solver):
        need(solver == 'osqp', 'unexpected solver')
        size = len(problem.h)
        lower = np.empty(size + len(problem.b))
        lower[:size] = -np.inf
        lower[size:] = problem.b
        upper = np.concatenate((problem.h, problem.b))
        if self.solver is None:
            self.solver = self.factory()
            self.solver.setup(P=problem.P, q=problem.q, A=self.matrix, l=lower, u=upper,
                              **CONFIG[self.arm])
        else:
            self.solver.update(q=problem.q, l=lower, u=upper)
        self.settings = self.solver.settings
        answer = self.solver.solve(raise_error=False)
        dual = answer.y
        return SimpleNamespace(x=answer.x, z=dual[:size] if dual is not None else None,
                               y=dual[size:] if dual is not None else None,
                               found=answer.info.status_val == 1, extras={'info':answer.info})

    def request(self, model, state, cid):
        previous = self.prior
        self.settings = None
        # Adapt the native solve to the same state-to-RHS, copy and gate code
        # as the fresh feedback experiment. No qpsolvers plugin is called.
        row, data, command = evaluate(model, state, 'osqp', (INPUT, self.solve))
        row.update(setup=previous is None, workspace_from=previous,
                   guess_from=previous if self.arm=='retained' else None)
        if self.arm == 'fresh' or not row['found'] or not row['finite_primal']:
            self.solver = self.prior = None
        else:
            # A rejected command and a starting iterate are different objects.
            # Keep a finite solved iterate even after a late or gate-rejected call.
            self.prior = cid
        return row, data, command


def collect(model, run, factory, timed):
    calls = []
    arrays = {k:v.copy() for k,v in model.fixed().items()}
    order = ARMS[run:] + ARMS[:run]
    matrix = sparse.vstack([model.G, model.A], format='csc')
    original = matrix.copy()

    def request(controller, t, state):
        cid = len(calls)
        if timed:
            start = perf_counter_ns()
        row, data, command = controller.request(model, state, cid)
        if timed:
            end = perf_counter_ns()
            elapsed = end-start
            need(elapsed > 0, 'nonpositive duration')
            late = elapsed > BUDGET_NS
            rest = max(MIN_REST_NS, elapsed)
            sleep(rest*1.e-9)
            released = perf_counter_ns()
        else:
            start = end = elapsed = late = rest = released = None
        effective = snapshot(controller.settings)
        if row['error'] is None:
            need(effective and all(effective[k] == v for k,v in CONFIG[controller.arm].items()),
                 'unexpected effective OSQP setting')
        row.update(id=cid, t=t, arm=controller.arm, recipients=[] if t<0 else ['deadline'],
                   start_ns=start, end_ns=end, ns=elapsed, late=late, rest_ns=rest,
                   after_rest_ns=released, settings=effective)
        calls.append(row)
        data['state'] = state.copy()
        arrays.update({f'{cid}_{k}':v for k,v in data.items()})
        return cid, command, late

    for arm in order:
        request(Native(arm, matrix, factory), -1, DESIRED.copy())
    controllers = {arm: Native(arm, matrix, factory) for arm in order}
    paths = {arm: [] for arm in order}
    tracks = {arm: (DESIRED.copy(), HOVER.copy(), -1) for arm in order}
    for t in range(STEPS):
        for arm in order:
            track = tracks[arm]
            if track is None:
                continue
            cid, command, late = request(controllers[arm], t, track[0])
            entry, tracks[arm] = deliver(model, 'deadline', t, cid, command, late, track)
            last = entry['last_accepted']
            entry.update(age=None if last < 0 else t-last, initial_hover=last < 0)
            paths[arm].append(entry)
    need(all(np.array_equal(arrays[k], v) for k,v in model.fixed().items()) and
         all(np.array_equal(getattr(matrix,k),getattr(original,k))
             for k in ('indices','indptr','data')), 'fixed problem changed')
    return calls, paths, arrays


def record(run, timed, out):
    import osqp
    from revision.dynamic.adapters import OSQP
    need(run in range(3) and OSQP == OPTIONS, 'settings or run mismatch')
    environment = roster()
    blas = [dict(api=v['internal_api'], version=v['version'], threads=v['num_threads'])
            for v in threadpool_info() if v['user_api']=='blas']
    if timed:
        need(environment['platform']=='Linux' and environment['affinity']==[12] and
             os.getenv('RICO_PACED') == '1' and blas and all(v['threads']==1 for v in blas),
             'requires paced, single-thread Linux guard on CPU 12')
        need((out.parent/'begin.json').is_file() and (out.parent/'load.csv').is_file(),
             'record via revision.guard')
    out.mkdir(parents=True, exist_ok=False)
    model = Standing()
    design = dict(schema=1, run=run, order=ARMS[run:]+ARMS[:run], settings=CONFIG,
                  N=N, steps=STEPS, dt=DT, pulses=PULSES, angle_limit_rad=ANGLE_LIMIT,
                  primal_limit=PRIMAL_LIMIT, budget_ns=BUDGET_NS, stack=STATIC,
                  timed=timed, min_rest_ns=MIN_REST_NS if timed else None,
                  environment=environment, blas=blas, source=sources(),
                  osqp_interface_sha256=sha(Path(inspect.getfile(osqp.OSQP))),
                  started_unix_ns=time_ns() if timed else None)
    calls, paths, data = collect(model, run, osqp.OSQP, timed)
    design['ended_unix_ns'] = time_ns() if timed else None
    need(design['source']==sources(), 'measurement source changed')
    dump(out/'design.json', design)
    dump(out/'calls.json', calls)
    dump(out/'paths.json', paths)
    with (out/'vectors.npz').open('xb') as f:
        np.savez_compressed(f, **data)
    dump(out/'receipt.json', {name: sha(out/name) for name in
                              ('design.json','calls.json','paths.json','vectors.npz')})
    print('timed' if timed else 'check only', run, len(calls), 'calls including 3 primes')
    for arm in ARMS:
        rows = [c for c in calls if c['arm']==arm and c['t']>=0]
        print(arm, len(rows), 'attempted,', sum(c['passed'] for c in rows), 'valid,',
              sum(x['accepted'] for x in paths[arm]), 'delivered,',
              sorted(set(c['status'] for c in rows)))
