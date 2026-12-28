"""Independent stage-coordinate checks for the inscribed square."""
import math

import numpy as np
from scipy.linalg import cho_factor, cho_solve

import problems
from revision.closed_loop import audit as base, periodic
from revision.closed_loop.audit import H, Q, R, TOL, need, norm
from revision.closed_loop.model import (ANGLE_LIMIT, DESIRED, DT, HORIZON, HOVER, MPC,
                                        PHASES, STEPS, schedule)

MU = .6
SLOPE = MU/math.sqrt(2.)
INNER = np.where(base.C == -MU, -SLOPE, base.C)


def controller():
    """Update the force rows on one private MPC object. Preserve its free law."""
    ctrl = MPC()
    qp = problems.srbd_mpc(horizon=HORIZON, dt=DT, form='condensed', mu=SLOPE)
    need(np.array_equal(ctrl.P, qp['P_dense']) and np.array_equal(ctrl.h, qp['h']) and
         np.array_equal(ctrl.G, np.kron(np.eye(HORIZON), base.C)) and
         np.array_equal(qp['G_dense'], np.kron(np.eye(HORIZON), INNER)) and
         np.array_equal(ctrl.h, np.tile(H, HORIZON)), 'unexpected model change')
    ctrl.G = qp['G_dense'].copy()
    ctrl.M = cho_solve(cho_factor(ctrl.P), ctrl.G.T)
    ctrl.D = ctrl.G @ ctrl.M
    return ctrl


def circle(u):
    """Signed excess for each foot in N. A positive value is outside."""
    f = u.reshape(*u.shape[:-1], 4, 3)
    return np.hypot(f[...,0], f[...,1]) - MU*f[...,2]


def optimality(start, plans, multipliers, A, B):
    # Recover future states from forces, then eliminate dynamics multipliers
    # by the backward costate recursion in physical coordinates.
    x = start
    future = []
    for u in plans.transpose(1,0,2):
        x = x @ A.T + u @ B.T
        future.append(x)
    adjoint = np.zeros_like(start)
    grad = np.empty_like(plans)
    for k in reversed(range(HORIZON)):
        w = (future[k]-DESIRED) @ Q + adjoint
        grad[:,k] = plans[:,k] @ R + w @ B + multipliers[:,k] @ INNER
        adjoint = w @ A
    excess = plans @ INNER.T - H
    return dict(stationarity=norm(grad), complementarity=norm(excess*multipliers),
                negative_dual=max(0., -float(multipliers.min())),
                primal_N=max(0., float(excess.max())),
                planned_circle_N=max(0., float(circle(plans).max())))


def validate(kind, phase, d, A, B):
    x, start, u = d['state'], d['start'], d['command']
    plans, dual, lost = d['plan'], d['multiplier'], d['planned_losses']
    n = len(u)
    need(0<n<=STEPS and x.shape==(n+1,13) and start.shape==(n,13) and u.shape==(n,12)
         and plans.shape==(n,HORIZON,12) and dual.shape==(n,HORIZON,24)
         and all(np.isfinite(a).all() for a in d.values()), 'episode dimensions or finiteness')
    need(np.array_equal(x[0], DESIRED) and np.array_equal(lost, schedule(kind,phase)),
         'initial state or loss pattern')
    hits = np.flatnonzero(np.abs(x[1:,:3]).max(axis=1) > ANGLE_LIMIT)
    need((not hits.size and n==STEPS) or hits.tolist()==[n-1], 'incorrect first exit')
    checks = optimality(start, plans, dual, A, B)
    checks.update(applied_square_N=max(0.,float(np.max(u @ INNER.T - H))),
                  applied_circle_N=max(0.,float(circle(u).max())))
    last = -1
    issued, initial, after = [], [], []
    for t in range(n):
        if kind in ('late','predict'):
            expect = plans[t-1,0] if t else HOVER
        else:
            if not lost[t]:
                last = t
            slot = t-last if kind=='buffer' else 0
            expect = plans[last,slot] if last>=0 else HOVER
        issued.append(expect)
        initial.append(base.step(x[t],expect,np.zeros(3)) if kind=='predict' else x[t])
        after.append(base.step(x[t],expect,base.expected_push(t)))
    checks.update(delivery_N=norm(u-issued), prediction=norm(start-initial),
                  transition=norm(x[1:]-after))
    need(all(math.isfinite(v) and v<=TOL for v in checks.values()),
         f'{kind} phase {phase} failed verification: {checks}')
    return checks


def local(ctrl, A, B):
    # The original Riccati calculation checks the gain against the condensed
    # controller. Its interiority test uses the outer bounds, so recheck here.
    point = base.local_analysis(A, B, ctrl)
    plan = (ctrl.K @ point['equilibrium'] + ctrl.c).reshape(HORIZON,12)
    slack = float(np.min(H-plan @ INNER.T))
    need(slack>1.e-6, 'fixed point touches the tighter square')
    point['min_equilibrium_slack_N'] = slack
    # One full unforced orbit covers every cyclic rotation of a periodic mask.
    # Check the plans and applied controls along the orbit, including memory.
    blocks = periodic.policy_blocks(A, B)
    expected = np.column_stack((ctrl.K[:,:12],ctrl.K[:,12]*DESIRED[12]+ctrl.c))
    need(norm(blocks-expected)<1.e-6, 'plan derivative or offset')
    point['periodic'] = {}
    for kind in ('isolated','burst','buffer'):
        period = PHASES[kind]
        on, miss = periodic.tick_maps(kind,A,B,blocks)
        mask = schedule(kind,0)[:period]
        product = np.eye(len(on))
        for lost in mask:
            product = (miss if lost else on) @ product
        M = product[:-1,:-1]
        initial = np.r_[np.linalg.solve(np.eye(len(M))-M, product[:-1,-1]),1.]
        y, margin = initial, np.inf
        for lost in mask:
            u = (blocks @ np.r_[y[:12],1.]).reshape(HORIZON,12)
            applied = y[12:24] if lost else u[0]
            margin = min(margin, np.min(H-u @ INNER.T), np.min(H-INNER @ applied))
            need(norm(y[:3])<ANGLE_LIMIT, 'periodic point outside model')
            y = (miss if lost else on) @ y
        error = norm(y-initial)
        need(margin>1.e-6 and error<TOL, 'periodic orbit outside interior or not closed')
        rho = float(max(abs(np.linalg.eigvals(M))))
        point['periodic'][kind] = dict(period=period, radius=rho, per_tick=rho**(1/period),
                                       min_slack_N=float(margin), closure=error)
    return point
