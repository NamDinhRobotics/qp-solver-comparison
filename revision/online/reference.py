"""Offline checks from direct force balance and independent condensed solutions."""
from dataclasses import dataclass
import numpy as np
import scipy.sparse as sp
from scipy.linalg import cho_factor, cho_solve

from revision.closed_loop.audit import (C, H, Q, R, expected_push, independent_model,
                                         need, norm, step)
from revision.closed_loop.model import DESIRED, STEPS
from .record import N, DIM

REF_TOL = 1.e-8
COST_TOL = 1.e-6


@dataclass
class Optimum:
    number: int
    state: np.ndarray
    u: np.ndarray
    equality_dual: np.ndarray
    inequality_dual: np.ndarray
    objective: float
    tracking: float
    residuals: dict
    direct_active_set: bool


def compare(a, b, label, atol=1.e-11):
    need(np.shape(a) == np.shape(b) and np.allclose(a, b, atol=atol, rtol=1.e-11), label)


def kkt(P, A, G, q, b, h, z, equality, inequality):
    v = G @ z - h
    return dict(equality=norm(A @ z-b), inequality_N=float(max(0., np.max(v))),
                stationarity=norm(P @ z + q + A.T @ equality + G.T @ inequality),
                negative_multiplier=float(max(0., -np.min(inequality))),
                complementarity=norm(v*inequality))


class Reference:
    """Build one reference model. Reuse a solution only for byte-identical states."""
    def __init__(self):
        F, B = independent_model()
        self.F, self.B = F, B
        self.q = np.r_[np.tile(-Q @ DESIRED, N), np.zeros(12*N)]
        self.h = np.tile(H, N)
        self.P = sp.diags(np.r_[np.tile(Q.diagonal(), N), np.tile(R.diagonal(), N)],
                          format='csc')
        left = sp.eye(13*N) - sp.kron(sp.eye(N, k=-1), F)
        self.A = sp.hstack([left, -sp.kron(sp.eye(N), B)], format='csc')
        self.G = sp.hstack([sp.csc_matrix((24*N, 13*N)), sp.kron(sp.eye(N), C)],
                           format='csc')
        self.D = self.G[:, 13*N:].toarray()
        self.S = np.empty((13*N, 13))
        self.T = np.zeros((13*N, 12*N))
        sx, su = np.eye(13), np.zeros((13, 12*N))
        for j in range(N):
            sx, su = F @ sx, F @ su
            su[:, j*12:j*12+12] += B
            self.S[13*j:13*j+13] = sx
            self.T[13*j:13*j+13] = su
        self.weights = np.tile(Q.diagonal(), N)
        self.W = self.T.T*self.weights
        Hc = self.W @ self.T + np.diag(np.tile(R.diagonal(), N))
        self.Hc = .5*(Hc + Hc.T)
        self.chol = cho_factor(self.Hc)
        self.cache = {}

    def check_fixed(self, fixed):
        """Compare the saved CSC matrices to a second construction from stage data."""
        for label in ('P', 'A', 'G'):
            expected = getattr(self, label)
            actual = sp.csc_matrix(tuple(fixed[label+'_'+k] for k in
                                          ('data', 'indices', 'indptr')), shape=expected.shape)
            actual.check_format(full_check=True)
            need(actual.has_canonical_format, 'noncanonical matrix')
            need(float(np.max(np.abs((actual-expected).data), initial=0.)) < 1.e-12,
                 'sparse mismatch ' + label)
        for label in ('q','h','F','B'):
            compare(fixed[label], getattr(self, label), label)
        forces = np.array([expected_push(t) for t in range(STEPS)])
        increments = np.array([step(np.zeros(13), np.zeros(12), f) for f in forces])
        compare(fixed['forces'], forces, 'push mismatch')
        compare(fixed['increments'], increments, 'impulse mismatch')

    def rhs(self, state):
        return np.r_[self.F @ state, np.zeros(13*(N-1))]

    def objective(self, state, u):
        error = self.S @ state - np.tile(DESIRED, N)
        lifted = self.T @ u
        tracking = .5*((self.weights*(error+lifted)) @ (error+lifted)
                       + np.tile(R.diagonal(), N) @ (u*u))
        condensed = (.5*(self.Hc @ u) + self.W @ error) @ u
        compare(tracking, condensed+.5*(self.weights*error) @ error,
                'cost reconstruction', atol=1.e-8)
        return float(condensed), float(tracking), self.S @ state + lifted

    def optimum(self, state):
        key = state.tobytes()
        if key in self.cache:
            return self.cache[key]
        g = self.W @ (self.S @ state - np.tile(DESIRED, N))
        u = cho_solve(self.chol, -g)
        bounded = bool(np.max(self.D @ u - self.h) > 1.e-10)
        if bounded:
            import quadprog
            result = quadprog.solve_qp(self.Hc, -g, -self.D.T, -self.h)
            u, lam = result[0], result[4]
        else:
            lam = np.zeros(24*N)
        obj, cost, lifted = self.objective(state, u)
        # Costates recover the equality multipliers in the submitted sparse form.
        y, future = np.empty((N, 13)), np.zeros(13)
        for j in range(N-1, -1, -1):
            future = self.F.T @ future - Q @ (lifted[13*j:13*j+13]-DESIRED)
            y[j] = future
        residual = kkt(self.P, self.A, self.G, self.q, self.rhs(state), self.h,
                       np.r_[lifted, u], y.ravel(), lam)
        need(all(np.isfinite(v) and v <= REF_TOL for v in residual.values()),
             f'independent reference failed {residual}')
        opt = Optimum(len(self.cache), state.copy(), u, y.ravel(), lam,
                      obj, cost, residual, bounded)
        self.cache[key] = opt
        return opt

    def candidate(self, ref, data):
        row = dict(reference=ref.number, ref_kkt=max(ref.residuals.values()),
                   ref_objective=ref.objective, ref_tracking=ref.tracking,
                   objective=None, tracking=None, cost_distance=None, tracking_distance=None,
                   candidate_first_N=None, candidate_horizon_N=None,
                   lifted_state_gap=None, candidate_kkt_max=None, cost_pass=False)
        x = data.get('x')
        if x is None or x.shape != (DIM,) or not np.isfinite(x).all():
            return row
        u = x[13*N:]
        objective, tracking, lifted = self.objective(ref.state, u)
        D = abs(objective-ref.objective)/max(1., abs(ref.objective))
        row.update(objective=objective, tracking=tracking, cost_distance=D,
                   tracking_distance=abs(tracking-ref.tracking)/max(1., ref.tracking),
                   candidate_first_N=norm(u[:12]-ref.u[:12]),
                   candidate_horizon_N=norm(u-ref.u), lifted_state_gap=norm(x[:13*N]-lifted),
                   cost_pass=D<=COST_TOL)
        y, z = data.get('y'), data.get('z')
        if (y is not None and z is not None and y.shape==(13*N,) and z.shape==(24*N,)
                and np.isfinite(y).all() and np.isfinite(z).all()):
            quality = kkt(self.P, self.A, self.G, self.q, self.rhs(ref.state), self.h, x, y, z)
            row['candidate_kkt_max'] = max(quality.values())
        return row

    def export(self, folder):
        entries = list(self.cache.values())
        data = {key: np.stack([getattr(r, key) for r in entries]) for key in
                ('state', 'u', 'equality_dual', 'inequality_dual',
                 'objective', 'tracking', 'direct_active_set')}
        data.update({'kkt_'+key: np.array([r.residuals[key] for r in entries])
                     for key in entries[0].residuals})
        with (folder/'references.npz').open('xb') as f:
            np.savez_compressed(f, **data)
