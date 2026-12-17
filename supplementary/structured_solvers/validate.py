"""Independent references in the original, uncondensed variable ordering."""
import hashlib
import numpy as np
from scipy import sparse as sp
from scipy.sparse.linalg import spsolve

FEAS, COST = 1e-7, 1e-6
REFERENCE_TOL = 1e-8


def digest(p):
    h = hashlib.sha256()
    for key in ('P', 'q', 'A', 'b', 'G', 'h'):
        a = p[key]
        arrays = (a.indptr, a.indices, a.data) if sp.issparse(a) else (a,)
        h.update(str((key, a.shape)).encode('ascii'))
        for value in arrays:
            h.update(np.asarray(value, dtype='<f8').tobytes())
    return h.hexdigest()


def objective(p, x):
    return float((p['P'] @ x / 2 + p['q']) @ x)


def reference(p):
    """Initialize with Clarabel, solve the linear KKT system, check all signs."""
    import clarabel
    P, q, A, b, G, h = (p[k] for k in ('P','q','A','b','G','h'))
    n, m = len(q), len(b)
    if (P - sp.diags(P.diagonal())).nnz or min(P.diagonal()) <= 0:
        raise ValueError("Expected positive diagonal Hessian")
    cones = [clarabel.ZeroConeT(m), clarabel.NonnegativeConeT(len(h))]
    settings = clarabel.DefaultSettings()
    settings.verbose = False
    settings.tol_gap_abs = settings.tol_gap_rel = settings.tol_feas = 1e-10
    initial = clarabel.DefaultSolver(P, q, sp.vstack((A, G), format='csc'),
                                     np.r_[b, h], cones, settings).solve()
    if str(initial.status) not in ('Solved', 'AlmostSolved'):
        raise RuntimeError('Reference status: ' + str(initial.status))
    active = np.flatnonzero(np.asarray(initial.s[m:]) < 1e-5).tolist()
    for _ in range(100):
        C = sp.vstack([A, G[active]], format='csc')
        kkt = sp.bmat([[P, C.T], [C, None]], format='csc')
        v = spsolve(kkt, np.r_[-q, b, h[active]])
        if not np.isfinite(v).all():
            raise ValueError('Non-finite KKT solution')
        x, y = v[:n], v[n:n+m]
        z = np.zeros_like(h)
        z[active] = v[n+m:]
        residual = G @ x - h
        if z.min() < -1e-10:
            active.remove(int(z.argmin()))
        elif residual.max() > 1e-10:
            active.append(int(residual.argmax()))
        else:
            break
    errors = dict(eq=max(abs(A @ x-b)), ineq=max(0., max(residual)),
                  dual=max(0., -min(z)), complementarity=max(abs(z*residual)),
                  stationarity=max(abs(P@x+q+A.T@y+G.T@z)))
    if not np.isfinite(list(errors.values())).all() or max(errors.values()) > REFERENCE_TOL:
        raise ValueError('Unverified reference: ' + str(errors))
    return x, dict(kkt=errors, objective=objective(p, x), active=len(active),
                   initialized_by=str(initial.status))


def check(p, x, ref, horizon):
    if x.shape != ref.shape or not np.isfinite(x).all():
        raise ValueError("Invalid primal vector")
    f = objective(p, x)
    fstar = objective(p, ref)
    eq = float(max(abs(p['A']@x-p['b']))) / max(1., float(max(abs(p['b']))))
    ineq = max(0., float(max(p['G']@x-p['h']))) / max(1., float(max(abs(p['h']))))
    cost = abs(f - fstar) / max(1., abs(fstar))
    offset = 13*horizon if horizon else 18
    force = float(max(abs(x[offset:offset+12] - ref[offset:offset+12])))
    full = float(max(abs(x-ref)))
    if not np.isfinite([eq, ineq, cost, force, full]).all():
        raise ValueError("Non-finite quality metric")
    return dict(objective=f, rel_objective_error=cost, rel_eq=eq, rel_ineq=ineq,
                first_force_inf_N=force, primal_inf_error=full,
                passed=bool(max(eq, ineq)<=FEAS and cost<=COST))
