"""Warm starting, decomposed under one perturbation model for every solver.

Three effects are routinely reported as one number called "the warm-start
speed-up". This script separates them on a single sequence of problems:

    cold  : a fresh solver object every step (setup + factorize + solve)
    reset : one persistent object, data updated, previous iterate DISCARDED
    warm  : one persistent object, data updated, previous iterate KEPT

cold/reset compares fresh setup with persistent reset. reset/warm compares
two update policies on persistent objects. The latter includes API-specific
reset work. Neither ratio isolates the cost of a single numerical operation.

Getting the reset leg right is the whole difficulty, because it has to mean
something different for each solver's API:

  OSQP    the `warm_start` setting (`warm_starting` from version 1.0) is
          turned off on the persistent object, so each solve restarts from
          zero while keeping the factorization.
  ProxQP  the shipped initial guess is recomputed every step; the warm leg
          switches `initial_guess` to WARM_START_WITH_PREVIOUS_RESULT, which
          must be set AFTER the first solve or the workspace is unpopulated.
  DAQP    `update()` retains the working set, so there is no reset by
          default. Passing a zeroed `sense` array clears the active-set flags
          while keeping the allocated workspace and the LDP representation.
  PIQP    the API used here exposes no warm-start setting, so the warm leg
          is unavailable in this experiment. It is reported as not available, not as a measured 1.00x.

The perturbation model is a closed loop. The sequence is generated once, by
solving each QP with a reference solver, applying the first control block of
its solution to the single-rigid-body dynamics, propagating the state and
shifting the reference. The resulting linear terms are recorded and replayed
to every solver, so the loop is genuinely closed and every solver still sees
exactly the same sequence; closing the loop separately per solver would give
each a different sequence and the comparison would no longer rest on one
perturbation model.

We vary the disturbance magnitude and report each sequence's median
relative change in q. Every successful solve is checked against an independent
floating-point reference computed by solving dense KKT equations. Validation
runs outside the timer. We report first-step force differences even when small
objective differences might suggest agreement. The ratio gate uses fixed
objective-distance and normalized feasibility thresholds. It does not impose
a robot-specific force tolerance or imply equivalent closed-loop performance.

The whole experiment is repeated (--reps) and the per-leg median of the
repeats is reported, together with the largest max/min spread across repeats.
That max/min spread describes repeat-to-repeat variation; it is not a
confidence interval or a statistical test of a warm-start effect.

    python warmstart_controlled.py --reps 3 --out new-warmstart.json
"""

import argparse
import json
import os
import platform
import statistics
import sys
import time
from ctypes import c_int

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import problems  # noqa: E402
import repro_measurement as rm

NU = 12          # 4 contacts x 3 force components
NX = 13          # SRBD state, gravity row included
OBJ_TOL = 1e-6   # distance to the independent numerical reference
FEAS_TOL = 1e-7  # normalized maximum inequality violation
KKT_TOL = 1e-9   # absolute numerical residual threshold for the reference
INTERIOR_TOL = 1e-7  # strictly positive slack threshold [N]
REFERENCE_KIND = 'independent dense active-set KKT solve in floating point'



def _condensing(horizon, dt=0.03):
    """S_x, S_u and the stage weights, matching problems.srbd_mpc."""
    foot = np.array([[0.19, 0.11, -0.30], [0.19, -0.11, -0.30],
                     [-0.19, 0.11, -0.30], [-0.19, -0.11, -0.30]])
    A_d, B_d = problems._srbd_matrices(12.0, np.array([0.07, 0.26, 0.24]),
                                       foot, dt)
    N = horizon
    Sx = np.zeros((N * NX, NX))
    Su = np.zeros((N * NX, N * NU))
    for k in range(N):
        Sx[k * NX:(k + 1) * NX, :] = np.linalg.matrix_power(A_d, k + 1)
        for j in range(k + 1):
            Su[k * NX:(k + 1) * NX, j * NU:(j + 1) * NU] = \
                np.linalg.matrix_power(A_d, k - j) @ B_d
    q_state = np.array([20., 20., 5., 10., 10., 50.,
                        .5, .5, .2, 1., 1., 1., 0.])
    Qbar = np.kron(np.eye(N), np.diag(q_state) + 1e-6 * np.eye(NX))
    return A_d, B_d, Sx, Su, Qbar


def _daqp_return(value,operation):
    """Reject failed setup/update before solving or reusing a workspace."""
    flag=value[0] if isinstance(value,tuple) and value else value
    if not isinstance(flag,(int,np.integer)) or flag<0:
        raise RuntimeError(f'DAQP {operation} failed or unsupported return: {value!r}')
    return value


def closed_loop_sequence(steps=100, horizon=10, seed=0, dt=0.03,
                         sigma=0.0):
    """A receding-horizon sequence produced by closing the loop.

    Preserve the historical protocol: zero-mean perturbations are applied to
    x[0:3] (orientation, rad) and x[9:12] (linear velocity, m/s). Earlier text
    called the first block angular rates; that description did not match the
    implementation. One numerical sigma is used in both blocks. This mixed-
    unit protocol is explicitly recorded rather than silently changed.

    Returns (P, G, h, [q_0 .. q_{steps-1}], info). The reference solver is
    DAQP through its native API; `info` records its exit flags, so a sequence
    generated from a failed solve cannot pass unnoticed.
    """
    if steps < 2 or horizon < 1 or not np.isfinite(sigma) or sigma < 0 or not np.isfinite(dt) or dt <= 0:
        raise ValueError('steps >= 2, horizon >= 1, positive finite dt and finite nonnegative sigma required')
    import daqp

    d0 = problems.srbd_mpc(horizon=horizon, form="condensed", seed=seed, dt=dt)
    P, G, h = d0["P_dense"], d0["G_dense"], d0["h"]
    A_d, B_d, Sx, Su, Qbar = _condensing(horizon, dt)
    N, ni = horizon, G.shape[0]

    Pc = np.ascontiguousarray(P)
    Gc = np.ascontiguousarray(G)
    hc = np.ascontiguousarray(h)
    blc = np.full(ni, -1e30)
    sense = np.zeros(ni, dtype=c_int)

    rng = np.random.default_rng(seed)
    x = np.zeros(NX)
    x[12] = -9.81
    x[3:6] = np.array([0.0, 0.0, 0.30])
    x[0:3] = rng.normal(0.0, 0.03, 3)
    x[9:12] = rng.normal(0.0, 0.05, 3)

    def linear_term(xc, t):
        xref = np.tile(xc, (N, 1))
        for k in range(N):
            xref[k, 0:3] = 0.0
            xref[k, 3:6] = np.array([0.4 * (t + dt * (k + 1)), 0.0, 0.30])
            xref[k, 9:12] = np.array([0.4, 0.0, 0.0])
            xref[k, 12] = -9.81
        return Su.T @ Qbar @ (Sx @ xc - xref.reshape(-1))

    qs, flags, trajectory_checks, t = [], [], [], 0.0
    for _ in range(steps):
        q = np.ascontiguousarray(linear_term(x, t))
        qs.append(q)
        m = daqp.Model()
        _daqp_return(m.setup(Pc,q,Gc,hc,blc,sense.copy()),"setup")
        xu, fval, exitflag, _ = m.solve()
        flags.append(int(exitflag))
        rm.native_primal(P,q,G,h,xu,int(exitflag)==1,"DAQP reference trajectory",feasibility_tol=1e-7)
        trajectory_checks.append(dict(step=len(qs)-1, exitflag=int(exitflag), first_control_N=np.asarray(xu[:NU]).tolist(),
                                      **rm.metrics(P,q,G,h,None,None,xu)))
        u0 = np.asarray(xu[:NU], dtype=float)   # close the loop
        x = A_d @ x + B_d @ u0
        if sigma > 0.0:                         # the disturbance being rejected
            x[0:3] += rng.normal(0.0, sigma, 3)
            x[9:12] += rng.normal(0.0, sigma, 3)
        t += dt

    rel = [float(np.linalg.norm(qs[i + 1] - qs[i]) / np.linalg.norm(qs[i]))
           for i in range(len(qs) - 1)]
    assert np.all(np.isfinite(P)) and all(np.all(np.isfinite(q)) for q in qs), \
        "non-finite problem data"
    from types import SimpleNamespace
    info = dict(sigma=float(sigma), protocol='historical_orientation_and_linear_velocity',
                disturbance_blocks=[dict(indices=[0,1,2], quantity='orientation',unit='rad'),
                                    dict(indices=[9,10,11],quantity='linear_velocity',unit='m/s')],
                seed=seed, dt=dt, steps=steps, horizon=horizon,
                reference_attempts=trajectory_checks,
                problem_hashes=rm.problem_fingerprint(SimpleNamespace(P=P,q=np.stack(qs),G=G,h=h,A=None,b=None)),
                median_rel_step=float(np.median(rel)),
                max_rel_step=float(np.max(rel)),
                min_rel_step=float(np.min(rel)),
                reference_solver="daqp (native API)",
                reference_exitflags=sorted(set(flags)),
                closed_loop=True)
    return P, G, h, qs, info


def med_ms(ts):
    return statistics.median(ts) * 1e3


def obj(P, q, x):
    x = np.asarray(x, dtype=float)
    return float(0.5 * x @ (P @ x) + q @ x)


def agree(a, b):
    if a is None or b is None:
        return None
    if len(a)!=len(b) or not len(a): raise ValueError("unaligned objective series")
    return max(abs(u - v) / max(1.0, abs(u)) for u, v in zip(a, b))


def _daqp_iter(info):
    """DAQP reports its iteration count in the info struct, under one of a
    few names depending on the binding version; None if unavailable."""
    for k in ("iter", "iterations", "nodes"):
        v = getattr(info, k, None) if not isinstance(info, dict) \
            else info.get(k)
        if isinstance(v, (int, float)):
            return int(v)
    return None


def reference_objectives(P, G, h, qs):
    """Legacy DAQP cross-check only. The experiment uses numerical_reference().

    Require declared success, a finite primal/objective and normalized primal
    violation <= 1e-7. For DAQP itself this is a same-solver comparison.
    """
    import daqp
    ni = G.shape[0]
    Pc = np.ascontiguousarray(P)
    Gc = np.ascontiguousarray(G)
    hc = np.ascontiguousarray(h)
    blc = np.full(ni, -1e30)
    out = []
    for q in qs:
        m = daqp.Model()
        _daqp_return(m.setup(Pc,np.ascontiguousarray(q),Gc,hc,blc,np.zeros(ni,dtype=c_int)),"setup")
        xu, fval, flag, _ = m.solve()
        out.append(rm.native_primal(P,q,G,h,xu,int(flag)==1,"DAQP reference",feasibility_tol=1e-7))
    return out


# Backwards-compatible callable name; retained callers receive a numerical
# reference with the same safeguards, never an exact-arithmetic certificate.
exact_reference = reference_objectives


def _reference_step(P, q, G, h, free):
    """Refine an independent active set and reject any failed KKT check.

    The small, strictly convex force QPs here usually have no binding rows.
    This direct check is intentionally specific to these instances. Singular
    systems or cycling cause an error, never a fallback to the solver tested.
    """
    n = len(q)
    active = []
    x = free
    lam = np.empty(0)
    for _ in range(2 * len(h) + 2):
        violation = G @ x - h
        if lam.size and lam.min() < -1e-10:
            del active[int(lam.argmin())]
        elif violation.max() > 1e-10:
            active.append(int(violation.argmax()))
        else:
            break
        C = G[active]
        K = np.block([[P, C.T], [C, np.zeros((len(active), len(active)))]])
        v = np.linalg.solve(K, np.r_[-q, h[active]])
        x, lam = v[:n], v[n:]
    else:
        raise ValueError('reference active-set refinement did not converge')
    multipliers = np.zeros(len(h))
    multipliers[active] = lam
    residuals = dict(
        inequality_violation_N=float(np.maximum(violation, 0.).max()),
        stationarity_inf=float(np.abs(P @ x + q + G.T @ multipliers).max()),
        dual_violation=float(np.maximum(-multipliers, 0.).max()),
        complementarity_inf=float(np.abs(multipliers * violation).max()))
    if not all(np.isfinite(r) and r <= KKT_TOL for r in residuals.values()):
        raise ValueError(f'failed numerical KKT check: {residuals}')
    return dict(**rm.metrics(P,q,G,h,None,None,x), first_control_N=x[:NU].tolist(),
                active_rows=active, minimum_unconstrained_slack_N=float((h-G @ free).min()),
                kkt_residuals=residuals)


def numerical_reference(P,G,h,qs):
    """Compute all independent reference solutions before any timing."""
    if not qs or not all(np.isfinite(x).all() for x in (P,G,h,qs)):
        raise ValueError('finite force QPs required')
    if not np.allclose(P, P.T, rtol=0, atol=1e-13):
        raise ValueError('reference Hessian must be symmetric')
    np.linalg.cholesky(P)
    free = np.linalg.solve(P, -np.stack(qs).T).T
    steps = [dict(index=i, **_reference_step(P,q,G,h,free[i])) for i,q in enumerate(qs)]
    return dict(kind=REFERENCE_KIND, kkt_tolerance=KKT_TOL, steps=steps,
                strictly_interior_count=sum(r['minimum_unconstrained_slack_N'] > INTERIOR_TOL for r in steps),
                strictly_interior_slack_N=INTERIOR_TOL)


def _score_attempts(leg, checks):
    """Attach per-step errors to successes, including preceding initialization."""
    if leg is None or checks is None:
        return
    for row in leg.get('initialization', []) + leg['attempts']:
        if row['status'] != 'ok':
            continue
        ref = checks['steps'][row['index']]
        diff = np.asarray(row['first_control_N']) - np.asarray(ref['first_control_N'])
        row['first_control_error_inf_N'] = float(np.abs(diff).max())
        row['relative_objective_distance'] = abs(row['objective']-ref['objective']) / max(1.,abs(ref['objective']))
        row['passes_numerical_gate'] = (row['relative_objective_distance'] <= OBJ_TOL
                                        and rm.primal_violation(row) <= FEAS_TOL)


def _attempt(call, extract, P, q, G, h, phase, index):
    """Time only the API call; inspect status and solution after stopping timer."""
    t0 = time.perf_counter_ns()
    result, error = None, None
    try:
        result = call()
    except Exception as exc:
        error = f'{type(exc).__name__}: {exc}'
    ms = (time.perf_counter_ns()-t0)*1e-6
    row = dict(index=index, phase=phase, ms=ms, status='error', solver_status=None)
    if error:
        row['error'] = error
        return row, result
    try:
        x, status, success, iterations = extract(result)
        row.update(solver_status=str(status), solver_declared_success=bool(success),
                   iterations=int(iterations) if iterations is not None else None)
        if not success:
            row.update(status='not_found', error='backend did not report success')
        else:
            row.update(rm.metrics(P,q,G,h,None,None,x), status='ok',
                       first_control_N=np.asarray(x[:NU], dtype=float).tolist())
            row['constraint_violation_N'] = float(row['rel_ineq_violation'] * max(1., np.abs(h).max()))
            if extract is _osqp_extract:
                row['rho_updates'] = int(result.info.rho_updates)
                if rm.finite_solution(result.y, len(h)):
                    row['stationarity_inf'] = float(np.abs(P @ x + q + G.T @ result.y).max())
    except Exception as exc:
        row.update(status='invalid', error=f'{type(exc).__name__}: {exc}')
    return row, result


def _collect(P,G,h,qs,call,extract,initialization=None,stop_on_failure=True):
    rows = []
    initial = [] if initialization is None else [initialization]
    if not initial or initial[0]['status']=='ok':
        for i,q in enumerate(qs):
            row, _ = _attempt(lambda:call(q),extract,P,q,G,h,'measurement',i)
            rows.append(row)
            if stop_on_failure and row['status']!='ok':
                break
    good = [r for r in rows if r['status']=='ok']
    complete = len(good)==len(qs) and all(r['status']=='ok' for r in initial)
    return dict(status='ok' if complete else ('partial_failure' if good else 'failed'),
                complete=complete, n_expected=len(qs), n_attempted=len(rows),
                n_ok=len(good), n_failed=len(rows)-len(good), n_unattempted=len(qs)-len(rows),
                initialization=initial, attempts=rows,
                median_ms=statistics.median(r['ms'] for r in rows) if complete else None,
                median_iters=statistics.median(r['iterations'] for r in good if r['iterations'] is not None)
                             if any(r['iterations'] is not None for r in good) else None,
                successful_latency=rm.latency([r['ms'] for r in good]),
                failed_latency=rm.latency([r['ms'] for r in rows if r['status']!='ok']))


def _osqp_extract(result):
    return result.x, result.info.status, int(result.info.status_val) in (1,2), result.info.iter


def _proxqp_extract(solver):
    status = str(solver.results.info.status).split('.')[-1]
    return solver.results.x,status,status=='PROXQP_SOLVED',solver.results.info.iter


def _piqp_extract(solver):
    status = str(solver.result.info.status).split('.')[-1]
    return solver.result.x,status,status=='PIQP_SOLVED',solver.result.info.iter


def _daqp_extract(result):
    x,_,flag,info = result
    return x,int(flag),int(flag)==1,_daqp_iter(info)


def legs_osqp(P,G,h,qs,check_termination=None,include_cold=True):
    import osqp
    import scipy.sparse as sp
    Pm,Am = sp.csc_matrix(P),sp.csc_matrix(G)
    lo = np.full(len(h),-np.inf)
    used = {}
    interval = {} if check_termination is None else {'check_termination':check_termination}
    def setup(q,warm):
        # Both supported API spellings are attempted only for compatibility.
        for kw in ('warm_starting','warm_start'):
            m=osqp.OSQP()
            try:
                m.setup(P=Pm,q=q,A=Am,l=lo,u=h,verbose=False,**interval,**{kw:warm})
                used['kw']=kw
                return m
            except (TypeError,ValueError) as exc:
                if kw not in str(exc) and 'setting' not in str(exc).lower():
                    raise
        raise RuntimeError('no recognized OSQP warm-start setting')
    def cold(q):
        m=setup(q,True)
        return m.solve()
    out={}
    if include_cold:
        out['cold']=_collect(P,G,h,qs,cold,_osqp_extract,stop_on_failure=False)
    for name,warm in (('reset',False),('warm',True)):
        holder={}
        def initialize():
            holder['m']=setup(qs[0],warm)
            return holder['m'].solve()
        initial,_=_attempt(initialize,_osqp_extract,P,qs[0],G,h,'initialization',0)
        if initial['status']=='ok':
            settings = holder['m'].settings
            used['check_termination']=int(settings.check_termination)
            used['settings']={k:getattr(settings,k) for k in ('eps_abs','eps_rel','max_iter','check_termination','scaling','adaptive_rho')}
            if check_termination is not None and used['check_termination'] != check_termination:
                initial.update(status='invalid', error='OSQP check interval differs from requested')
        def call(q):
            holder['m'].update(q=q)
            return holder['m'].solve()
        out[name]=_collect(P,G,h,qs,call,_osqp_extract,initial)
    return out,dict(warm_setting=used.get('kw'),check_termination=used.get('check_termination'),observed_settings=used.get('settings'),
                    reset='warm starting disabled; factorization retained',settings='backend defaults otherwise')


def legs_proxqp(P,G,h,qs):
    import proxsuite
    IG=proxsuite.proxqp.InitialGuess
    observed={}
    def fresh(q):
        qp=proxsuite.proxqp.dense.QP(P.shape[0],0,G.shape[0])
        qp.settings.verbose=False
        qp.settings.eps_primal_inf=1e-9
        qp.init(P,q,None,None,G,None,h)
        return qp
    def cold(q):
        qp=fresh(q);qp.solve();return qp
    out={'cold':_collect(P,G,h,qs,cold,_proxqp_extract,stop_on_failure=False)}
    for name,warm in (('reset',False),('warm',True)):
        holder={}
        def initialize():
            holder['qp']=fresh(qs[0]);holder['qp'].solve();return holder['qp']
        initial,_=_attempt(initialize,_proxqp_extract,P,qs[0],G,h,'initialization',0)
        if initial['status']=='ok':
            settings = holder['qp'].settings
            observed.update(eps_abs=float(settings.eps_abs),eps_rel=float(settings.eps_rel),max_iter=int(settings.max_iter),
                            initial_guess=str(settings.initial_guess))
        if initial['status']=='ok' and warm:
            holder['qp'].settings.initial_guess=IG.WARM_START_WITH_PREVIOUS_RESULT
        def call(q):
            qp=holder['qp'];qp.update(g=q);qp.solve();return qp
        out[name]=_collect(P,G,h,qs,call,_proxqp_extract,initial)
    return out,dict(eps_primal_inf=1e-9,non_default=True,observed_settings=observed,
                    warm='WARM_START_WITH_PREVIOUS_RESULT after initial solve',
                    reset='default initial guess recomputed on persistent solver')


def legs_piqp(P,G,h,qs):
    import piqp
    Pf,Gf=np.asfortranarray(P),np.asfortranarray(G)
    lower=np.full(len(h),-np.inf);xinf=np.full(len(qs[0]),np.inf)
    observed={}
    def setup(q):
        s=piqp.DenseSolver();s.settings.verbose=False
        s.setup(Pf,q,None,None,Gf,lower,h,-xinf,xinf)
        return s
    def cold(q):
        s=setup(q);s.solve();return s
    out={'cold':_collect(P,G,h,qs,cold,_piqp_extract,stop_on_failure=False),'warm':None}
    holder={}
    def initialize():
        holder['s']=setup(qs[0]);holder['s'].solve();return holder['s']
    initial,_=_attempt(initialize,_piqp_extract,P,qs[0],G,h,'initialization',0)
    if initial['status']=='ok':
        settings = holder['s'].settings
        observed.update(eps_abs=float(settings.eps_abs),eps_rel=float(settings.eps_rel),max_iter=int(settings.max_iter))
    def call(q):
        s=holder['s'];s.update(c=q);s.solve();return s
    out['reset']=_collect(P,G,h,qs,call,_piqp_extract,initial)
    return out,dict(observed_settings=observed,warm='unavailable in the PIQP API used here',reset='persistent solver with c updated')


def legs_daqp(P,G,h,qs):
    import daqp
    ni=len(h)
    Pc,Gc,hc=np.ascontiguousarray(P),np.ascontiguousarray(G),np.ascontiguousarray(h)
    lower=np.full(ni,-1e30);zeros=np.zeros(ni,dtype=c_int)
    qs=[np.ascontiguousarray(q,dtype=np.float64) for q in qs]
    def setup(q):
        m=daqp.Model();_daqp_return(m.setup(Pc,q,Gc,hc,lower,zeros.copy()),"setup");return m
    def cold(q):
        m=setup(q);return m.solve()
    out={'cold':_collect(P,G,h,qs,cold,_daqp_extract,stop_on_failure=False)}
    for name,reset in (('reset',True),('warm',False)):
        holder={}
        # Keep one distinct zero array per update. The binding may mutate it.
        reset_sense = iter([zeros.copy() for _ in qs]) if reset else None
        def initialize():
            holder['m']=setup(qs[0]);return holder['m'].solve()
        initial,_=_attempt(initialize,_daqp_extract,P,qs[0],G,h,'initialization',0)
        def call(q):
            m=holder['m']
            if reset:_daqp_return(m.update(None,q,None,None,None,next(reset_sense)),"update")
            else:_daqp_return(m.update(None,q,None,None,None),"update")
            return m.solve()
        out[name]=_collect(P,G,h,qs,call,_daqp_extract,initial)
    return out,dict(reset='zero sense arrays allocated before timing; clearing via update is timed',warm='working set retained')


RUNNERS={'OSQP':legs_osqp,'ProxQP':legs_proxqp,'PIQP':legs_piqp,'DAQP':legs_daqp}
GENERIC_NAME={'OSQP':'osqp','ProxQP':'proxqp','PIQP':'piqp','DAQP':'daqp'}


def legs_generic(P,G,h,qs,solver):
    from qpsolvers import Problem,solve_problem
    # Preserve historical timing scope: Problem construction precedes timing.
    probs={id(q):Problem(P,q,G,h) for q in qs}
    def extract(s):
        return s.x,rm.backend_status(s),bool(s.found),None
    cold=_collect(P,G,h,qs,lambda q:solve_problem(probs[id(q)],solver=solver),extract,stop_on_failure=False)
    prev=None;n_guessed=0
    def warm(q):
        nonlocal prev,n_guessed
        kwargs={} if prev is None else dict(initvals=prev)
        n_guessed+=int(prev is not None)
        sol=solve_problem(probs[id(q)],solver=solver,**kwargs)
        return sol
    attempts=[]
    for i,q in enumerate(qs):
        row,sol=_attempt(lambda:warm(q),extract,P,q,G,h,'measurement',i)
        attempts.append(row)
        if row['status']!='ok':break
        prev=np.array(sol.x,copy=True)
    complete=len(attempts)==len(qs) and all(r['status']=='ok' for r in attempts)
    warmed=dict(complete=complete,status='ok' if complete else 'partial_failure',attempts=attempts,
                n_expected=len(qs),n_attempted=len(attempts),n_ok=sum(r['status']=='ok' for r in attempts),
                n_failed=sum(r['status']!='ok' for r in attempts),n_unattempted=len(qs)-len(attempts),
                median_ms=statistics.median(r['ms'] for r in attempts) if complete else None)
    warmed.update(initialization=[], successful_latency=rm.latency([r['ms'] for r in attempts if r['status']=='ok']),
                  failed_latency=rm.latency([r['ms'] for r in attempts if r['status']!='ok']))
    return dict(cold=cold,warm=warmed,n_guessed=n_guessed,
                settings='wrapper defaults; ProxQP native legs use a different infeasibility threshold')


def spread(vals):
    vals=[v for v in vals if v is not None and v>0]
    return max(vals)/min(vals) if len(vals)>1 else None


def environment():
    env=dict(platform=platform.platform(),machine=platform.machine(),python=platform.python_version(),numpy=np.__version__)
    env.update(rm.version_map(('osqp','proxsuite','piqp','daqp','qpsolvers','scipy','highspy','quadprog','scs','clarabel','qpalm','ecos','cvxopt')))
    return env


def _quality(legs,ref):
    """Evaluate the same fixed thresholds on every measured step and repeat."""
    gaps, feas, forces, violations, failures = {}, {}, {}, {}, {}
    for name, records in legs.items():
        if not records:
            continue
        rows = [a for r in records for a in r['attempts']]
        gaps[name] = max(agree(ref,[a['objective'] for a in r['attempts']]) for r in records)
        feas[name] = max(rm.primal_violation(a) for a in rows)
        if all('first_control_error_inf_N' in a for a in rows):
            forces[name] = max(a['first_control_error_inf_N'] for a in rows)
            violations[name] = max(a['constraint_violation_N'] for a in rows)
            failures[name] = sum(not a['passes_numerical_gate'] for a in rows)
    obj_ok = all(g <= OBJ_TOL for g in gaps.values())
    feasible_ok = all(g <= FEAS_TOL for g in feas.values())
    return dict(obj_gap_vs_reference=gaps, primal_violation_max=feas,
                first_control_error_inf_N_max=forces, constraint_violation_N_max=violations,
                n_outside_numerical_gate=failures, obj_ok=obj_ok, feasibility_comparable=feasible_ok,
                objective_reference_target_met=obj_ok, quality_comparable=obj_ok and feasible_ok,
                objective_comparison_rule=f'max relative objective distance <= {OBJ_TOL:g}',
                feasibility_comparison_rule=f'max normalized violation <= {FEAS_TOL:g}')


def _check_reference(ref, checks, n):
    if len(ref) != n or not np.isfinite(ref).all():
        raise ValueError('aligned finite reference required')
    if checks is not None:
        rows = checks['steps']
        if len(rows) != n or any(r['index'] != i or r['objective'] != ref[i] for i,r in enumerate(rows)):
            raise ValueError('reference objectives and controls differ in alignment')


def measure(P,G,h,qs,reps,ref,checks=None):
    _check_reference(ref, checks, len(qs))
    if reps<1 or not qs:
        raise ValueError('positive reps and aligned finite reference required')
    from types import SimpleNamespace
    def isolated():
        return np.array(P,copy=True),np.array(G,copy=True),np.array(h,copy=True),[np.array(q,copy=True) for q in qs]
    def fingerprint(p,g,b,sequence):
        return rm.problem_fingerprint(SimpleNamespace(P=p,q=np.stack(sequence),G=g,h=b,A=None,b=None))
    records={name:[] for name in RUNNERS};generic={name:[] for name in RUNNERS}
    for rep in range(reps):
        for name,fn in RUNNERS.items():
            try:
                pi,gi,hi,qi=isolated();before=fingerprint(pi,gi,hi,qi)
                legs,note=fn(pi,gi,hi,qi)
                for leg in legs.values():
                    _score_attempts(leg, checks)
                after=fingerprint(pi,gi,hi,qi)
                if before!=after:
                    for leg in legs.values():
                        if leg is not None:
                            leg.update(complete=False,status='invalid_input_mutation')
                records[name].append(dict(repetition=rep,legs=legs,note=note,input_integrity=dict(unchanged=before==after,before=before,after=after)))
            except Exception as exc:
                records[name].append(dict(repetition=rep,error=f'{type(exc).__name__}: {exc}'))
            try:
                pi,gi,hi,qi=isolated();before=fingerprint(pi,gi,hi,qi)
                result=legs_generic(pi,gi,hi,qi,GENERIC_NAME[name])
                for key in ('cold','warm'):
                    _score_attempts(result[key], checks)
                after=fingerprint(pi,gi,hi,qi)
                result['input_integrity']=dict(unchanged=before==after,before=before,after=after)
                if before!=after:
                    for key in ('cold','warm'):result[key].update(complete=False,status='invalid_input_mutation')
                generic[name].append(result)
            except Exception as exc:
                generic[name].append(dict(error=f'{type(exc).__name__}: {exc}'))
    results={};floors=[]
    for name,repetitions in records.items():
        required=('cold','reset') if name=='PIQP' else ('cold','reset','warm')
        complete=all('error' not in r and all(r['legs'].get(k) and r['legs'][k]['complete'] for k in required) for r in repetitions)
        rec=dict(status='ok' if complete else 'failed',reps=reps,complete=complete,
                 repetitions=repetitions,generic_repetitions=generic[name],
                 warm_leg_available=name!='PIQP',reference_kind=checks['kind'] if checks is not None else 'caller-provided objectives only',
                 validation_timed=False,setup_reuse=None,warm_start=None,total=None,
                 cold_ms=None,reset_ms=None,warm_ms=None,obj_ok=False,quality_comparable=False)
        grows=generic[name]
        gok=all('error' not in r and r['cold']['complete'] and r['warm']['complete'] for r in grows)
        rec['generic_complete']=gok;rec['generic_speedup']=None
        if gok:
            gquality=_quality({k:[r[k] for r in grows] for k in ('cold','warm')},ref)
            rec['generic_quality']=gquality
            rec['generic_cold_ms']=statistics.median(r['cold']['median_ms'] for r in grows)
            rec['generic_warm_ms']=statistics.median(r['warm']['median_ms'] for r in grows)
            rec['generic_steps_with_guess']=[r['n_guessed'] for r in grows]
            if gquality['quality_comparable']:
                rec['generic_speedup']=rec['generic_cold_ms']/rec['generic_warm_ms']
        else:rec['generic_error']='incomplete or failed generic repetition; raw attempts retained'
        if not complete:
            rec['error']='incomplete or failed native repetition; raw attempts retained'
            results[name]=rec;continue
        byleg={k:[r['legs'][k] for r in repetitions] for k in required}
        medians={k:[r['median_ms'] for r in rs] for k,rs in byleg.items()}
        for k,vals in medians.items():rec[k+'_ms']=statistics.median(vals)
        rec.update(_quality(byleg,ref))
        rec['note']=repetitions[0]['note']
        rec['objective_scope']='max gap across every measured step and repetition'
        rec['repetition_medians_ms']=medians
        rec['leg_consistency']={k:max(agree([a['objective'] for a in c['attempts']],[a['objective'] for a in r['attempts']]) for c,r in zip(byleg['cold'],byleg[k])) for k in required if k!='cold'}
        rec['median_iters']={}
        for k,rs in byleg.items():
            vals=[a['iterations'] for r in rs for a in r['attempts'] if a['iterations'] is not None]
            if vals:rec['median_iters'][k]=statistics.median(vals)
        ds=[v for v in (spread(vs) for vs in medians.values()) if v is not None]
        rec['drift']=max(ds) if ds else None
        if ds:floors.append(max(ds))
        if rec['quality_comparable']:
            rec['setup_reuse']=rec['cold_ms']/rec['reset_ms']
            if rec['warm_ms'] is not None:
                rec['warm_start']=rec['reset_ms']/rec['warm_ms']
                rec['total']=rec['cold_ms']/rec['warm_ms']
        else:
            rec['status']='quality_mismatch'
            rec['ratio_suppressed_reason']='one or more legs failed the stated objective or feasibility comparison'
        results[name]=rec
    return results,max(floors) if floors else None


def osqp_check_termination_probe(P,G,h,qs,intervals=(25,1),ref=None,checks=None,reps=1):
    """Persistent reset versus warm *within* each check interval.

    Each repetition gets a fresh persistent object for each leg, initialized
    once on q[0] and then replayed over the whole sequence, including q[0].
    """
    if reps < 1 or not qs:
        raise ValueError('positive reps and nonempty sequence required')
    if checks is None:
        checks = numerical_reference(P,G,h,qs)
    if ref is None:
        ref = [r['objective'] for r in checks['steps']]
    _check_reference(ref, checks, len(qs))
    out = {}
    for ct in intervals:
        legs = {'reset':[], 'warm':[]}
        for _ in range(reps):
            batch, _ = legs_osqp(P,G,h,qs,check_termination=ct,include_cold=False)
            for name in legs:
                _score_attempts(batch[name], checks)
                legs[name].append(batch[name])
        complete = all(r['complete'] for rs in legs.values() for r in rs)
        quality = _quality(legs,ref) if complete else None
        valid = complete and quality['quality_comparable']
        def summary(rs):
            ok = all(r['complete'] for r in rs)
            return dict(complete=ok, repetitions=rs,
                        median_ms=statistics.median(r['median_ms'] for r in rs) if ok else None,
                        median_iters=statistics.median(r['median_iters'] for r in rs) if ok else None)
        reset, warm = summary(legs['reset']), summary(legs['warm'])
        out[str(ct)] = dict(reset=reset, warm=warm, quality=quality, complete=complete,
                            check_termination=ct, ratio_scope='reset / warm at this same interval',
                            warm_start=reset['median_ms']/warm['median_ms'] if valid else None,
                            iter_ratio=reset['median_iters']/warm['median_iters'] if valid and warm['median_iters'] else None,
                            ratio_valid=valid)
    return out


def main():
    ap=argparse.ArgumentParser()
    ap.add_argument('--steps',type=int,default=60)
    ap.add_argument('--horizon',type=int,default=10)
    ap.add_argument('--reps',type=int,default=3)
    ap.add_argument('--sigmas',default='0,2e-5,1e-4,5e-4,2e-3',help='historical orientation/linear-velocity disturbance magnitudes')
    ap.add_argument('--out',default='new-warmstart.json')
    a=ap.parse_args()
    try:sigmas=[float(x) for x in a.sigmas.split(',')]
    except ValueError:ap.error('sigmas must be comma-separated numbers')
    if a.steps<2 or a.horizon<1 or a.reps<1 or not sigmas or any(not np.isfinite(x) or x<0 for x in sigmas):
        ap.error('steps >= 2; positive horizon/reps; finite nonnegative sigmas required')
    rm.require_new_output(a.out)
    out=dict(schema=4,steps=a.steps,horizon=a.horizon,reps=a.reps,env=environment(),
             obj_tol=OBJ_TOL,feas_tol=FEAS_TOL,reference_kind=REFERENCE_KIND,sweep=[])
    floors=[]
    for sigma in sigmas:
        P,G,h,qs,info=closed_loop_sequence(a.steps,a.horizon,sigma=sigma)
        checks=numerical_reference(P,G,h,qs)
        ref=[row['objective'] for row in checks['steps']]
        res,floor=measure(P,G,h,qs,a.reps,ref,checks)
        probe=osqp_check_termination_probe(P,G,h,qs,ref=ref,checks=checks,reps=a.reps)
        if floor is not None:floors.append(floor)
        out['sweep'].append(dict(perturbation=info,reference_objectives=ref,reference_checks=checks,drift_floor=floor,results=res,osqp_check_termination=probe))
        print(f"sigma={sigma:g}, median relative q step={info['median_rel_step']:.6g}",flush=True)
        for name,row in res.items():
            print(f"  {name}: {row['status']}; cold={row.get('cold_ms')}, reset={row.get('reset_ms')}, warm={row.get('warm_ms')}, warm ratio={row.get('warm_start')}",flush=True)
    out['drift_floor']=max(floors) if floors else None
    rm.write_json_new(a.out,out)
    print('wrote',a.out)


if __name__=='__main__':
    main()
