"""Independent uncondensed checks of each MPC plan, delivery and state transition."""
import numpy as np
from .model import (HORIZON, DT, STEPS, MASS, INERTIA, DESIRED, HOVER, ARM, PULSES,
                    ANGLE_LIMIT)

Q = np.diag([20., 20., 5., 10., 10., 50., .5, .5, .2, 1., 1., 1., 0.]) + 1.e-6*np.eye(13)
R = 1.e-5*np.eye(12)
C = np.kron(np.eye(4), np.array([[1.,0.,-.6],[-1.,0.,-.6],[0.,1.,-.6],
                                 [0.,-1.,-.6],[0.,0.,1.],[0.,0.,-1.]]))
H = np.tile([0.,0.,0.,0.,250.,-5.], 4)
FOOT = np.array([[.19,.11,-.30], [.19,-.11,-.30], [-.19,.11,-.30], [-.19,-.11,-.30]])
TOL = 1.e-8


def need(cond, info):
    if not cond:
        raise ValueError(info)


def norm(a):
    return float(np.max(np.abs(a)))


def step(x, u, force):
    """Forward Euler written as moment and force balance, without generator matrices."""
    nxt = x.copy()
    nxt[:6] += DT*x[6:12]
    feet = u.reshape(4, 3)
    moment = np.cross(FOOT, feet).sum(axis=0) + np.cross(ARM, force)
    nxt[6:9] += DT*moment/INERTIA
    nxt[9:12] += DT*(feet.sum(axis=0)+force)/MASS
    nxt[11] += DT*x[12]
    return nxt


def independent_model():
    zero, idle, no_load = np.zeros(13), np.zeros(12), np.zeros(3)
    A = np.column_stack([step(e, idle, no_load) for e in np.eye(13)])
    B = np.column_stack([step(zero, u, no_load) for u in np.eye(12)])
    return A, B


def riccati(A, B):
    """First unconstrained input by backward dynamic programming."""
    S = np.zeros_like(Q)
    s = np.zeros(13)
    for _ in range(HORIZON):
        weight = Q + S
        offset = s - Q @ DESIRED
        Huu = R + B.T @ weight @ B
        K = np.linalg.solve(Huu, -B.T @ weight @ A)
        c = np.linalg.solve(Huu, -B.T @ offset)
        S = A.T @ weight @ (A + B @ K)
        s = A.T @ (offset + weight @ B @ c)
    return K, c


def local_analysis(A, B, controller):
    """Local maps about a constant equilibrium with strictly slack force rows."""
    K0, c = riccati(A, B)
    need(norm(controller.A-A) < 1.e-12 and norm(controller.B-B) < 1.e-12,
         'dynamics matrices')
    need(norm(controller.K[:12]-K0) < 1.e-6 and norm(controller.c[:12]-c) < 1.e-6,
         'Riccati and condensed gains disagree')
    F, L, K = A[:12, :12], B[:12], K0[:, :12]
    immediate = F + L @ K
    stale = np.block([[F, L], [K, np.zeros((12, 12))]])
    predictor = np.block([[F, L], [K @ F, K @ L]])
    offset = A[:12, 12]*DESIRED[12] + L @ (c + K0[:, 12]*DESIRED[12])
    point = np.r_[np.linalg.solve(np.eye(12)-immediate, offset), DESIRED[12]]
    u = (controller.K @ point + controller.c).reshape(HORIZON, 12)
    slack = float(np.min(H - u @ C.T))
    need(slack > 1.e-6 and norm(A @ point + B @ u[0]-point) < 1.e-8,
         'no strictly interior equilibrium')
    spectral = {name: float(np.max(np.abs(np.linalg.eigvals(M))))
                for name, M in [('immediate', immediate), ('late', stale),
                                ('predict', predictor)]}
    need(abs(spectral['immediate'] - spectral['predict']) < 1.e-9,
         'delay-compensated nonzero spectrum')
    return dict(radius=spectral, min_equilibrium_slack_N=slack,
                equilibrium=point.tolist(), max_gain_difference=norm(controller.K[:12]-K0),
                max_constant_difference=norm(controller.c[:12]-c))


def expected_push(t):
    for start, fx, fy in PULSES:
        if start <= t < start+4:
            return np.array([fx, fy, 0.])
    return np.zeros(3)


def validate(kind, phase, arrays, A, B):
    x, initial, commands = arrays['state'], arrays['start'], arrays['command']
    plans, lam, losses = arrays['plan'], arrays['multiplier'], arrays['planned_losses']
    n = len(commands)
    need(0 < n <= STEPS and x.shape == (n+1, 13) and initial.shape == (n, 13)
         and commands.shape == (n, 12) and plans.shape == (n, HORIZON, 12)
         and lam.shape == (n, HORIZON, 24) and losses.shape == (STEPS,),
         'incorrect episode dimensions')
    need(all(np.isfinite(value).all() for value in arrays.values()), 'nonfinite archive')
    need(norm(x[0] - DESIRED) == 0., 'initial state')
    expected = np.zeros(STEPS, dtype=bool)
    if kind == 'isolated':
        expected[phase::10] = True
    elif kind in ('burst', 'buffer'):
        for entry in range(phase-30, STEPS, 30):
            expected[max(0, entry):max(0, entry+3)] = True
    need(np.array_equal(expected, losses), 'incorrect delivery schedule')
    hits = np.flatnonzero(np.max(np.abs(x[1:, :3]), axis=1) > ANGLE_LIMIT)
    need((not len(hits) and n == STEPS) or (len(hits) == 1 and int(hits[0]) == n-1),
         'inconsistent stopping condition')
    prev = -1
    transition, prediction, delivery = 0., 0., 0.
    for t in range(n):
        if kind in ('late', 'predict'):
            expect_u = plans[t-1, 0] if t else HOVER
        else:
            if not expected[t]:
                prev = t
            index = t-prev if kind == 'buffer' else 0
            expect_u = plans[prev, index] if prev >= 0 else HOVER
        expect_x = step(x[t], expect_u, np.zeros(3)) if kind == 'predict' else x[t]
        delivery = max(delivery, norm(expect_u-commands[t]))
        prediction = max(prediction, norm(expect_x-initial[t]))
        transition = max(transition, norm(step(x[t], commands[t], expected_push(t))-x[t+1]))
    future = []
    state = initial.copy()
    for k in range(HORIZON):
        state = state @ A.T + plans[:, k, :] @ B.T
        future.append(state)
    adjoint = np.zeros_like(initial)
    stationarity = 0.
    for k in range(HORIZON-1, -1, -1):
        w = (future[k] - DESIRED) @ Q + adjoint
        grad = plans[:, k, :] @ R + w @ B + lam[:, k, :] @ C
        stationarity = max(stationarity, norm(grad))
        adjoint = w @ A
    excess = plans @ C.T - H
    checks = dict(primal_N=float(max(0., np.max(excess))),
                  applied_N=float(max(0., np.max(commands @ C.T - H))),
                  dual=float(max(0., -np.min(lam))),
                  complementarity=norm(excess*lam), stationarity=stationarity,
                  transition=transition, prediction=prediction, delivery=delivery)
    need(all(value <= TOL for value in checks.values()), f'validation failed {checks}')
    return checks


def metrics(arrays, count):
    delta = arrays['state'][1:count+1]-DESIRED
    u = arrays['command'][:count]
    stage = .5*np.sum((delta @ Q)*delta, axis=1)
    penalty = .5*np.sum((u @ R)*u, axis=1)
    error = np.linalg.norm(delta[:, 3:6], axis=1)
    angle = np.linalg.norm(delta[:, :3], axis=1)
    speed = np.linalg.norm(delta[:, 9:12], axis=1)
    def rms(a):
        return float(np.sqrt(np.mean(a*a)))
    return dict(steps=count, lost=int(arrays['planned_losses'][:count].sum()),
                rms_position_mm=1000.*rms(error), peak_position_mm=float(np.max(error)*1000),
                rms_attitude_deg=float(np.degrees(rms(angle))),
                peak_component_rad=norm(delta[:, :3]),
                rms_speed_mps=rms(speed), tracking_cost=float(stage.sum()),
                force_cost=float(penalty.sum()), total_cost=float((stage+penalty).sum()),
                applied_peak_N=norm(u),
                active_plans=int(np.count_nonzero(
                    np.max(arrays['plan'][:count] @ C.T - H, axis=(1,2)) >= -1.e-6)))
