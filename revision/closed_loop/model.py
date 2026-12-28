"""Controlled SRBD standing balance under specified command delivery schedules."""
import numpy as np
from scipy.linalg import cho_factor, cho_solve

import problems
from warmstart_controlled import _condensing

HORIZON = 10
STEPS = 120
DT = .03
MASS = 12.
HEIGHT = .30
INERTIA = np.array([.07, .26, .24])
ARM = np.array([0., 0., .03])
ANGLE_LIMIT = .10
PULSES = ((12, 14., 0.), (43, 0., -15.), (76, -10., 12.), (100, 11., 9.))
PHASES = {'immediate': 1, 'late': 1, 'predict': 1, 'isolated': 10,
          'burst': 30, 'buffer': 30}
DESIRED = np.zeros(13)
DESIRED[5], DESIRED[12] = HEIGHT, -9.81
HOVER = np.tile([0., 0., MASS*9.81/4], 4)


def force_series():
    forces = np.zeros((STEPS, 3))
    for t0, x, y in PULSES:
        forces[t0:t0+4] = [x, y, 0.]
    return forces


def perturbations():
    f = force_series()
    increments = np.zeros((STEPS, 13))
    increments[:, 6:9] = DT*np.cross(ARM, f)/INERTIA
    increments[:, 9:12] = DT*f/MASS
    return increments


def schedule(kind, phase):
    t = np.arange(STEPS)
    if kind == 'isolated':
        return t % 10 == phase
    if kind in ('burst', 'buffer'):
        return (t - phase) % 30 < 3
    return np.zeros(STEPS, dtype=bool)


class MPC:
    """Unique constrained minimizer of the fixed-geometry tracking problem.

    First use the affine unconstrained map, then solve the dual active set
    when a force bound is violated. The audit checks every candidate with a
    second, uncondensed calculation in ordinary floating point.
    """
    def __init__(self):
        d = problems.srbd_mpc(horizon=HORIZON, form='condensed', dt=DT)
        self.A, self.B, Sx, Su, Q = _condensing(HORIZON, DT)
        self.P, self.G, self.h = d['P_dense'], d['G_dense'], d['h']
        W = Su.T @ Q
        factor = cho_factor(self.P)
        self.K = cho_solve(factor, -W @ Sx)
        self.c = cho_solve(factor, W @ np.tile(DESIRED, HORIZON))
        self.M = cho_solve(factor, self.G.T)
        self.D = self.G @ self.M

    def solve(self, x):
        free = self.K @ x + self.c
        excess = self.G @ free - self.h
        lam = np.zeros_like(self.h)
        active = []
        for _ in range(2*len(lam)):
            violation = excess - self.D @ lam if active else excess.copy()
            violation[active] = -np.inf
            j = int(np.argmax(violation))
            if violation[j] <= 1.e-10:
                u = free - self.M @ lam if active else free
                return u.reshape(HORIZON, 12), lam.reshape(HORIZON, 24)
            active.append(j)
            # A negative multiplier blocks this equality-constrained step.
            # Move to the first zero crossing and drop the blocking row.
            while active:
                proposed = np.linalg.solve(self.D[np.ix_(active, active)], excess[active])
                bad = np.flatnonzero(proposed < 0.)
                if not bad.size:
                    lam[active] = proposed
                    break
                old = lam[active]
                fractions = old[bad] / (old[bad] - proposed[bad])
                first = int(np.argmin(fractions))
                lam[active] = old + fractions[first]*(proposed - old)
                lam[active.pop(int(bad[first]))] = 0.
        raise ArithmeticError('active-set iterations exhausted')


def rollout(controller, kind, phase):
    disturbances = perturbations()
    lost = schedule(kind, phase)
    states = [DESIRED.copy()]
    pending = HOVER.copy()
    saved = np.tile(HOVER, (HORIZON, 1))
    age = 0
    solves, plans, duals, applied = [], [], [], []
    for t in range(STEPS):
        x = states[-1]
        # The predictor knows the currently applied input and the nominal
        # dynamics. It is deliberately blind to the force during this step.
        start = controller.A @ x + controller.B @ pending if kind == 'predict' else x
        u, lam = controller.solve(start)
        if kind in ('late', 'predict'):
            command = pending
            pending = u[0]
        elif lost[t]:
            age += 1
            command = saved[age if kind == 'buffer' else 0]
        else:
            saved = u
            age = 0
            command = u[0]
        solves.append(start)
        plans.append(u)
        duals.append(lam)
        applied.append(command)
        states.append(controller.A @ x + controller.B @ command + disturbances[t])
        # A model-validity marker, not a robot safety or fall criterion.
        if np.max(np.abs(states[-1][:3])) > ANGLE_LIMIT:
            break
    return dict(state=np.array(states), start=np.array(solves), plan=np.array(plans),
                multiplier=np.array(duals), command=np.array(applied),
                planned_losses=lost)
