"""SRBD trajectory construction and independent reference solutions.

A scalar simulation generates one trajectory, subsequently replayed to all APIs.
Each QP includes control slots for all four feet, even when a foot is off the
ground. The reference instead eliminates swing controls explicitly.
"""
from dataclasses import dataclass
from hashlib import sha256
from time import perf_counter_ns, sleep

import numpy as np
import scipy.sparse as sp

import problems
from warmstart_controlled import _condensing

DT = 0.03
NSTEP = 60
HALF_CYCLE = 6
NOISE = 1.e-4
SETTINGS = {
    'baseline': (0.60, 5., 250.),
    'stress': (0.35, 5., 45.),
    'trot': (0.60, 5., 100.),
}
ACTIVE_TOL = 1.e-6  # N, geometric tightness, not multiplier size
REF_TOL = 1.e-8


def need(test, message):
    if not test:
        raise ValueError(message)


def infnorm(x):
    return float(np.max(np.abs(x), initial=0.))


def digest(*xs):
    h = sha256()
    for x in xs:
        if sp.issparse(x):
            h.update(str(x.shape).encode())
            h.update(digest(x.indices, x.indptr, x.data).encode())
        else:
            v = np.ascontiguousarray(x)
            h.update(str((v.dtype.str, v.shape)).encode())
            h.update(v.tobytes())
    return h.hexdigest()


@dataclass
class Scenario:
    name: str
    N: int
    seed: int
    Ad: np.ndarray
    Bd: np.ndarray
    Sx: np.ndarray
    Su: np.ndarray
    Q: np.ndarray
    P: np.ndarray
    G: np.ndarray
    h: np.ndarray
    sparse_P: sp.csc_matrix
    sparse_A: sp.csc_matrix
    sparse_G: sp.csc_matrix

    def fingerprint(self):
        return digest(self.Ad, self.Bd, self.Sx, self.Su, self.Q, self.P, self.G,
                      self.h, self.sparse_P, self.sparse_A, self.sparse_G)


def model(N, name, seed):
    mu, fmin, fmax = SETTINGS[name]
    kw = dict(horizon=N, dt=DT, seed=seed, mu=mu, fz_min=fmin, fz_max=fmax)
    s = problems.srbd_mpc(form='sparse', **kw)
    d = problems.srbd_mpc(form='condensed', **kw)
    Ad, Bd, Sx, Su, Q = _condensing(N, DT)
    need(np.array_equal(s['h'], d['h']) and
         np.array_equal(s['G'][:, 13*N:].toarray(), d['G_dense']),
         'force constraints disagree')
    need(infnorm(s['A'][:, :13*N] @ Su + s['A'][:, 13*N:].toarray()) < 1.e-10,
         'incorrect lifting of control variables')
    # For every support mode used here there is a witness carrying mg.
    nf = 2 if name == 'trot' else 4
    need(fmin < 12.*9.81/nf < fmax, 'nominal load outside support bounds')
    return Scenario(name, N, seed, Ad, Bd, Sx, Su, Q, d['P_dense'], d['G_dense'],
                    d['h'], s['P'], s['A'], s['G'])


def supports(name, t, N):
    stance = np.ones((N, 4), dtype=bool)
    if name == 'trot':
        left = ((t + np.arange(N)) // HALF_CYCLE) % 2 == 0
        stance[:, [0, 3]] = left[:, None]
        stance[:, [1, 2]] = ~left[:, None]
    return stance


def stage_bounds(m, stance):
    # A foot in swing has fz in [0,0]. The original four pyramid faces then
    # enforce fx=fy=0. Prove/reference this by eliminating all three components.
    h = m.h.reshape(-1, 6).copy()
    h[~stance.ravel()] = 0.
    return h.ravel()


def command(m, x, t, time_s):
    k = DT*(1.+np.arange(m.N))
    goal = np.tile(x, (m.N, 1))
    goal[:, :3] = 0.
    if m.name == 'stress':
        # Fixed contacts, reversing desired velocities and alternating load.
        # An aggressive tracking task need not be exactly achievable.
        phase = (t // HALF_CYCLE) % 4
        vx = (1.3, -1.3, 1.3, -1.3)[phase]
        vy = (0.65, 0.65, -0.65, -0.65)[phase]
        vz = (0.45, -0.45, 0.45, -0.45)[phase]
        goal[:, 3] = x[3] + vx*k
        goal[:, 4] = x[4] + vy*k
        goal[:, 5] = .30 + np.sign(vz)*.035
        goal[:, 6:9] = 0.
        goal[:, 9:12] = [vx, vy, vz]
    else:
        goal[:, 3] = .4*(time_s + k)
        goal[:, 4] = 0.
        goal[:, 5] = .30
        goal[:, 9:12] = [.4, 0., 0.]
        # Historical baseline copies x[6:9] to the reference, as submitted.
        if m.name == 'trot':
            goal[:, 6:9] = 0.
    goal[:, 12] = -9.81
    return goal.ravel()


def kkt(m, q, h, stance, u, lam):
    """Check the reduced strictly convex force QP and lifted swing equalities."""
    support = np.repeat(stance.ravel(), 3)
    rows = np.repeat(stance.ravel(), 6)
    gap = m.G @ u - h
    grad = m.P @ u + q + m.G.T @ lam
    # Each omitted variable has equality f=0 and free dual -grad.
    return dict(stationarity=infnorm(grad[support]), swing_N=infnorm(u[~support]),
                inequality_N=float(max(0., np.max(gap))),
                dual_violation=float(max(0., -np.min(lam))),
                swing_multiplier=infnorm(lam[~rows]),
                complementarity=infnorm(gap * lam))


def optimum(m, q, h, stance):
    import quadprog

    support = np.repeat(stance.ravel(), 3)
    rows = np.repeat(stance.ravel(), 6)
    H = m.P[np.ix_(support, support)]
    B = m.G[np.ix_(rows, support)]
    result = quadprog.solve_qp(H, -q[support], -B.T, -h[rows])
    u = np.zeros(len(q))
    lam = np.zeros(len(h))
    u[support] = result[0]
    lam[rows] = result[4]
    residuals = kkt(m, q, h, stance, u, lam)
    need(all(np.isfinite(v) and v <= REF_TOL for v in residuals.values()),
         f'independent reference failed KKT check {residuals}')
    return u, lam


def baseline_action(m, q):
    # This is the trajectory driver only. It is not the reference for scoring.
    import daqp

    s = daqp.Model()
    ret = s.setup(m.P, q, m.G, m.h.copy(), np.full(len(m.h), -1.e30),
                  np.zeros(len(m.h), dtype=np.intc))
    flag = ret[0] if isinstance(ret, tuple) else ret
    need(flag >= 0, 'DAQP trajectory setup failed')
    u, _, flag, _ = s.solve()
    need(flag == 1 and np.isfinite(u).all() and np.max(m.G @ u - m.h) <= 1.e-6,
         'DAQP trajectory solve failed')
    return u[:12].copy()


def rest_after(ns):
    """Optional thermal pacing. This runs only after a complete operation."""
    sleep(max(.0005, ns*1.e-9))


def generate(m, steps=NSTEP, paced=False):
    rng = np.random.default_rng(m.seed)
    x = np.zeros(13)
    x[12], x[5] = -9.81, .30
    x[0:3] = rng.normal(0., .03, 3)
    x[9:12] = rng.normal(0., .05, 3)
    out = []
    time_s = 0.
    # Match the multiplication order of the submitted sequence.
    W = m.Su.T @ m.Q
    for t in range(steps):
        if paced:
            start = perf_counter_ns()
        stance = supports(m.name, t, m.N)
        h = stage_bounds(m, stance)
        goal = command(m, x, t, time_s)
        q = W @ (m.Sx @ x - goal)
        sparse_q = np.r_[-m.Q @ goal, np.zeros(len(q))]
        b = np.r_[m.Ad @ x, np.zeros(13*(m.N-1))]
        u, lam = optimum(m, q, h, stance)
        action = baseline_action(m, q) if m.name == 'baseline' else u[:12].copy()
        out.append(dict(stance=stance, h=h, goal=goal, q=q, sparse_q=sparse_q, b=b,
                        x0=x, ref=u, multiplier=lam, applied=action))
        x = m.Ad @ x + m.Bd @ action
        x[0:3] += rng.normal(0., NOISE, 3)
        x[9:12] += rng.normal(0., NOISE, 3)
        time_s += DT
        if paced:
            rest_after(perf_counter_ns() - start)
    return {k: np.stack([d[k] for d in out]) for k in out[0]}


def inspect(m, rec):
    """Audit support, common lifting, q, reference KKT and closed-loop replay."""
    need(all(np.isfinite(a).all() for a in rec.values()), 'nonfinite trajectory')
    prev = None
    rows = []
    steps = len(rec['q'])
    need(all(len(v) == steps for v in rec.values()), 'unaligned trajectory')
    rng = np.random.default_rng(m.seed)
    x = np.zeros(13)
    x[12], x[5] = -9.81, .30
    x[:3] = rng.normal(0., .03, 3)
    x[9:12] = rng.normal(0., .05, 3)
    time_s = 0.
    for t in range(steps):
        d = {k: v[t] for k, v in rec.items()}
        stance, h, u = d['stance'], d['h'], d['ref']
        lam = d['multiplier']
        need(np.array_equal(stance, supports(m.name, t, m.N))
             and np.array_equal(h, stage_bounds(m, stance)), 'support mismatch')
        need(infnorm(d['x0'] - x) < 1.e-9 and
             infnorm(d['goal'] - command(m, x, t, time_s)) < 1.e-9,
             'trajectory or command mismatch')
        g = d['goal']
        need(infnorm(d['q'] - m.Su.T @ (m.Q @ (m.Sx @ x - g))) < 1.e-8 and
             infnorm(d['sparse_q'] - np.r_[-m.Q @ g, np.zeros(len(u))]) < 1.e-9,
             'linear terms disagree')
        lift = np.r_[m.Sx @ x + m.Su @ u, u]
        need(infnorm(m.sparse_A @ lift - d['b']) < 1.e-9 and
             infnorm(m.sparse_G @ lift - m.G @ u) < 1.e-9, 'lifting error')
        residual = kkt(m, d['q'], h, stance, u, lam)
        need(all(np.isfinite(v) and v <= REF_TOL for v in residual.values()), 'KKT')
        cmd_gap = infnorm(d['applied'] - u[:12])
        need(cmd_gap < 1.e-3, 'trajectory driver and reference disagree')
        slack = h - m.G @ u
        tight = (np.abs(slack) <= ACTIVE_TOL).reshape(m.N, 4, 6) & stance[:, :, None]
        changed = int(np.count_nonzero(tight != prev)) if t else None
        shifted = int(np.count_nonzero(tight[:-1] != prev[1:])) if t else None
        first = stance[0]
        switch = bool(t and (first != rec['stance'][t-1, 0]).any())
        soon = bool(t + 1 < steps and (first != rec['stance'][t+1, 0]).any())
        where = ('initial' if not t else 'at' if switch else 'before' if soon else
                 'after' if rows[-1]['switch'] else 'other')
        cost = float((.5 * m.P @ u + d['q']) @ u)
        err = lift[:13*m.N] - g
        tracking = float(.5*(err @ (m.Q @ err) + 1.e-5 * u @ u))
        rows.append(dict(t=t, support=np.flatnonzero(first).tolist(), switch=switch,
                         window=where, command_jump=t > 0 and m.name == 'stress'
                         and t % HALF_CYCLE == 0, active=int(tight.sum()),
                         first_active=int(tight[0].sum()),
                         friction=int(tight[:, :, :4].sum()), upper=int(tight[:, :, 4].sum()),
                         lower=int(tight[:, :, 5].sum()),
                         first_friction=int(tight[0, :, :4].sum()),
                         first_upper=int(tight[0, :, 4].sum()),
                         first_lower=int(tight[0, :, 5].sum()),
                         changed=changed, shifted_change=shifted,
                         relative_q_change=(float(np.linalg.norm(d['q']-rec['q'][t-1]) /
                                                  np.linalg.norm(rec['q'][t-1])) if t else None),
                         objective=cost, tracking=tracking, residual=residual,
                         trajectory_action_error_N=cmd_gap))
        x = m.Ad @ x + m.Bd @ d['applied']
        x[:3] += rng.normal(0., NOISE, 3)
        x[9:12] += rng.normal(0., NOISE, 3)
        time_s += DT
        prev = tight
    return rows
