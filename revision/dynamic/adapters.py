"""Native and generic QP replay paths. All post-solve checks run outside timers."""
from dataclasses import dataclass
from itertools import product
from time import perf_counter_ns

import daqp
import numpy as np
import osqp
import proxsuite
from qpsolvers import Problem, solve_problem
from scipy import sparse as sp

from .sequence import digest, need


OSQP = dict(verbose=False, eps_abs=1.e-8, eps_rel=1.e-8,
            check_termination=25, adaptive_rho_interval=25, max_iter=6000)
PROX = dict(verbose=False, eps_primal_inf=1.e-9, eps_abs=1.e-8,
            eps_rel=0., max_iter=100, max_iter_in=300)
FORMS = ('condensed', 'sparse')
APIS = ('daqp', 'proxqp', 'osqp', 'osqp_generic')


def plan(scenario):
    tasks = []
    for form, api in product(FORMS, APIS):
        if api == 'osqp_generic':
            legs = ['cold', 'guess']
        else:
            legs = ['cold', 'reset', 'warm']
            if scenario == 'trot':
                legs.append('restart')
        tasks.extend((form, api, leg) for leg in legs)
    return tasks


def status_name(status):
    return str(status).split('.')[-1]


def checked(ret):
    flag = int(ret[0] if isinstance(ret, tuple) else ret)
    if flag < 0:
        raise RuntimeError(f'DAQP setup or update returned {flag}')
    return flag


@dataclass
class Result:
    x: np.ndarray
    z: np.ndarray
    y: np.ndarray
    status: str
    success: bool
    iters: int | None
    rho_updates: int | None = None


class Path:
    """One ordered replay of one policy; each path owns its solver instance."""

    def __init__(self, m, d, form, api, leg):
        self.api, self.form, self.leg = api, form, leg
        self.sparse = form == 'sparse'
        self.trot = m.name == 'trot'
        self.backend = None
        self.prev = None
        self.settings = {}
        self.size = 25*m.N if self.sparse else 12*m.N
        self.nineq = 24*m.N
        self.neq = 13*m.N if self.sparse else 0
        self.q = d['sparse_q' if self.sparse else 'q']
        self.h = d['h']
        self.b = d['b'] if self.sparse else None
        P = m.sparse_P if self.sparse else m.P
        G = m.sparse_G if self.sparse else m.G
        A = m.sparse_A if self.sparse else None
        self.P, self.G, self.A = P, G, A
        if api == 'daqp':
            self.P = np.ascontiguousarray(P.toarray() if self.sparse else P)
            self.G = np.ascontiguousarray(sp.vstack([G, A]).toarray()
                                          if self.sparse else G)
            self.low = np.full(self.nineq + self.neq, -1.e30)
            self.high = np.hstack([self.h, self.b]) if self.sparse else self.h
            self.sense = np.zeros(len(self.low), dtype=np.intc)
            self.sense[self.nineq:] = 5  # immutable active equality, RHS in bupper
        elif api == 'proxqp':
            # Always initialize a lower vector. Some sparse bindings do not
            # safely handle an omitted lower argument on a one-sided QP.
            self.prox_low = np.full(self.nineq, -np.inf)
            if not self.sparse:
                self.P = np.asfortranarray(P)
                self.G = np.asfortranarray(G)
        else:
            self.P = sp.csc_matrix(P)
            self.G = sp.csc_matrix(G)
            if api == 'osqp':
                self.G = sp.vstack([G, A], format='csc') if self.sparse else self.G
                low = np.full(self.h.shape, -np.inf)
                self.low = np.hstack([low, self.b]) if self.sparse else low
                self.high = np.hstack([self.h, self.b]) if self.sparse else self.h

    def prepare(self, t, switch):
        """Create views, independent reset flags and Problem containers outside timer."""
        self.t = t
        self.prior = self.prev
        self.fresh = (self.api == 'osqp_generic' or self.leg == 'cold'
                      or self.backend is None or (switch and self.leg == 'restart'))
        self.guess = (self.leg == 'guess' and self.prev is not None)
        if self.fresh:
            self.backend = None
        self.api_flag = None
        self.arr = None
        self.use_sense = self.fresh or self.leg == 'reset'
        self.rhs_changes = self.sparse or self.trot
        self.qnow = self.q[t]
        if self.api == 'daqp':
            self.arr = self.sense.copy() if self.use_sense else None
            self.ub = self.high[t] if self.rhs_changes or self.fresh else None
        elif self.api == 'osqp':
            self.ub = self.high[t] if self.rhs_changes else None
            self.lb = self.low[t] if self.sparse else None
        elif self.api == 'osqp_generic':
            self.problem = Problem(self.P, self.qnow, self.G, self.h[t], self.A,
                                   self.b[t] if self.sparse else None)

    def solve(self):
        """Only set up or update the selected API, then solve."""
        if self.api == 'daqp':
            if self.fresh:
                self.backend = daqp.Model()
                self.api_flag = checked(self.backend.setup(
                    self.P, self.qnow, self.G, self.ub, self.low, self.arr))
            else:
                self.api_flag = checked(self.backend.update(
                    None, self.qnow, None, self.ub, None, self.arr))
            return self.backend.solve()
        if self.api == 'proxqp':
            if self.fresh:
                module = proxsuite.proxqp.sparse if self.sparse else proxsuite.proxqp.dense
                self.backend = module.QP(self.size, self.neq, self.nineq)
                opts = self.backend.settings
                for key, value in PROX.items():
                    setattr(opts, key, value)
                opts.initial_guess = proxsuite.proxqp.InitialGuess.EQUALITY_CONSTRAINED_INITIAL_GUESS
                self.backend.init(self.P, self.qnow, self.A,
                                  self.b[self.t] if self.sparse else None,
                                  self.G, self.prox_low, self.h[self.t])
            else:
                self.backend.update(g=self.qnow,
                                    b=self.b[self.t] if self.sparse else None,
                                    u=self.h[self.t] if self.trot else None)
            self.backend.solve()
            return self.backend.results
        if self.api == 'osqp':
            if self.fresh:
                self.backend = osqp.OSQP()
                self.backend.setup(P=self.P, q=self.qnow, A=self.G,
                                   l=self.low[self.t], u=self.high[self.t],
                                   warm_starting=self.leg != 'reset', **OSQP)
            else:
                self.backend.update(q=self.qnow, l=self.lb, u=self.ub)
            return self.backend.solve(raise_error=False)
        return solve_problem(self.problem, solver='osqp',
                             initvals=self.prior if self.guess else None,
                             raise_error=False, **OSQP)

    def extract(self, raw):
        if self.api == 'daqp':
            x, _, flag, info = raw
            dual = info['lam']
            it = info.get('iter', info.get('iterations'))
            self.settings = dict(equality_sense=5, numeric='package defaults',
                                 storage='dense full-space' if self.sparse else 'dense')
            return Result(x, dual[:self.nineq], dual[self.nineq:], str(int(flag)),
                          flag == 1, None if it is None else int(it))
        if self.api == 'proxqp':
            status = status_name(raw.info.status)
            settings = self.backend.settings
            opts = {k: getattr(settings, k) for k in PROX}
            need(opts == PROX, 'ProxQP settings differ from requested')
            self.settings = dict(opts, storage=self.form)
            self.mode = status_name(settings.initial_guess)
            return Result(raw.x, raw.z, raw.y, status,
                          status == 'PROXQP_SOLVED', int(raw.info.iter))
        if self.api == 'osqp':
            info = raw.info
            opts = {k: getattr(self.backend.settings, k) for k in OSQP}
            need(opts == OSQP and bool(self.backend.settings.warm_starting) ==
                 (self.leg != 'reset'), 'OSQP settings differ from requested')
            self.settings = dict(opts, warm_starting=bool(self.backend.settings.warm_starting))
            return Result(raw.x, raw.y[:self.nineq], raw.y[self.nineq:],
                          str(info.status), int(info.status_val) == 1,
                          int(info.iter), int(info.rho_updates))
        info = raw.extras['info']
        self.settings = dict(OSQP, passed_via='qpsolvers', warm_starting='OSQP default')
        return Result(raw.x, raw.z, raw.y, str(info.status),
                      bool(raw.found) and int(info.status_val) == 1,
                      int(info.iter), int(info.rho_updates))

    def fingerprint(self):
        xs = [self.P, self.G, self.q, self.h]
        if self.A is not None:
            xs.extend([self.A, self.b])
        if self.api in ('daqp', 'osqp'):
            xs.extend([self.low, self.high])
        elif self.api == 'proxqp':
            xs.append(self.prox_low)
        return digest(*xs)

    def execute(self, t, switch, timed):
        self.prepare(t, switch)
        entry = dict(t=t, setup=self.fresh, supplied_guess=self.guess,
                     success=False, status='exception', error=None, iterations=None)
        if timed:
            start = perf_counter_ns()
        try:
            raw = self.solve()
        except Exception as exc:
            elapsed = perf_counter_ns() - start if timed else None
            entry['error'] = f'{type(exc).__name__}: {exc}'
            self.backend = self.prev = None
            entry['ns'] = elapsed
            return entry, None
        elapsed = perf_counter_ns() - start if timed else None
        answer = self.extract(raw)
        x = np.asarray(answer.x, dtype=np.float64)
        entry.update(ns=elapsed, iterations=answer.iters, status=answer.status,
                     api_flag=self.api_flag, rho_updates=answer.rho_updates,
                     declared=bool(answer.success))
        if self.api == 'proxqp':
            entry['initial_guess'] = self.mode
        if answer.success and x.shape == (self.size,) and np.isfinite(x).all():
            if self.api == 'proxqp' and self.fresh and self.leg in ('warm', 'restart'):
                self.backend.settings.initial_guess = (
                    proxsuite.proxqp.InitialGuess.WARM_START_WITH_PREVIOUS_RESULT)
            self.prev = np.array(x, copy=True) if self.leg == 'guess' else None
            entry['success'] = True
            return entry, answer
        if answer.success:
            entry['error'] = 'invalid primal'
        self.backend = self.prev = None
        return entry, None
