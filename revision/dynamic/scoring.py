"""Measure returned controls in one common condensed cost, and in physical units."""
import numpy as np
from .sequence import infnorm, need

OBJECTIVE_GATE = 1.e-6
PRIMAL_GATE = 1.e-7


def score(m, d, ref, t, form, x, z, y):
    """Recompute all metrics in the original units. Never reuse an API objective."""
    h, b = d['h'][t], d['b'][t]
    q = d['q'][t]
    sparse = form == 'sparse'
    need(x.shape == ((25 if sparse else 12)*m.N,) and np.isfinite(x).all(),
         'invalid primal shape')
    need(z.shape == (24*m.N,) and y.shape == ((13 if sparse else 0)*m.N,),
         'invalid dual shape')
    u = x[-12*m.N:]
    err = u - d['ref'][t]
    bound = m.G @ u - h
    violation = float(max(0., np.max(bound)))
    eq = infnorm(m.sparse_A @ x - b) if sparse else 0.
    p = m.P @ u
    obj = float((.5*p + q) @ u)
    rel = abs(obj - ref['objective']) / max(1., abs(ref['objective']))
    relative_primal = max(violation / max(1., infnorm(h)), eq / max(1., infnorm(b)))
    # Positive tracking loss contains the term dropped in condensed notation.
    # Its state vector is lifted from controls even for an inexact sparse solve.
    traj = m.Sx @ d['x0'][t] + m.Su @ u
    state_error = traj - d['goal'][t]
    tracking = float(.5 * (state_error @ (m.Q @ state_error) + 1.e-5 * u @ u))
    gap = abs(tracking - ref['tracking']) / max(1., ref['tracking'])
    swing = ~np.repeat(d['stance'][t].ravel(), 3)
    dual_finite = bool(np.isfinite(z).all() and np.isfinite(y).all())
    metrics = dict(objective=obj, relative_cost_distance=rel,
                   tracking=tracking, relative_tracking_distance=gap,
                   violation_N=violation, eq_inf=eq, relative_primal=relative_primal,
                   swing_N=infnorm(u[swing]), first_error_N=infnorm(err[:12]),
                   all_error_N=infnorm(err),
                   lifted_state_gap_inf=infnorm(x[:13*m.N]-traj) if sparse else 0.,
                   primal_cost_pass=bool(relative_primal <= PRIMAL_GATE and
                                          rel <= OBJECTIVE_GATE),
                   dual_finite=dual_finite)
    if dual_finite:
        if sparse:
            grad = m.sparse_P @ x + d['sparse_q'][t] + m.sparse_G.T @ z + m.sparse_A.T @ y
        else:
            grad = p + q + m.G.T @ z
        metrics.update(stationarity_inf=infnorm(grad), complementarity_inf=infnorm(z*bound),
                       dual_violation=float(max(0., -np.min(z))))
    need(np.isfinite(list(metrics.values())).all(), 'nonfinite diagnostic')
    return metrics
