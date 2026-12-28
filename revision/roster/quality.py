"""Joint condensed and full-space reference. No timed solver is called here."""
import numpy as np
from scipy.linalg import solve_triangular

from ..audit_qps import norm, residuals
from .design import need


def feasible_cost(d,x):
    return float(.5*x@(d['P']@x)+d['q']@x)


def solve_active(c):
    """Refine the active rows by direct saddle-point solves, checking every exit."""
    P,q,G,h = (c[k] for k in ('P','q','G','h'))
    need(norm(P-P.T)<1e-12, 'Hessian symmetry')
    np.linalg.cholesky(P)
    seen = set()
    active = []
    n = len(q)
    for _ in range(120):
        key = tuple(sorted(active))
        need(key not in seen, 'working-set cycle')
        seen.add(key)
        B = G[active]
        m = len(active)
        K = np.block([[P,B.T],[B,np.zeros((m,m))]])
        v = np.linalg.solve(K, np.r_[-q,h[active]])
        need(np.isfinite(v).all(), 'nonfinite reference')
        x = v[:n]
        z = np.zeros(len(h))
        z[active] = v[n:]
        margins = G@x-h
        if np.min(z) < -1.e-10:
            active.remove(int(np.argmin(z)))
        elif np.max(margins) > 1.e-10:
            active.append(int(np.argmax(margins)))
        else:
            return x,z,sorted(active)
    raise ArithmeticError('no accepted reference')


def reference(c,s):
    """Eliminate the full-space equalities a second way. Check both KKT systems."""
    H,g = c['P'],c['q']
    P,q,A,b,G,h = (s[k] for k in ('P','q','A','b','G','h'))
    nx = len(b)
    nu = len(g)
    n = nu//12
    need(len(q)==nx+nu and nu==12*n and nx==13*n and G.shape==(24*n,nx+nu),
         'full-space dimensions')
    need(not G[:,:nx].any() and np.array_equal(G[:,nx:],c['G']) and
         np.array_equal(h,c['h']), 'unequal force polytopes')
    L = A[:,:nx]
    need(not np.triu(L,1).any() and (L.diagonal()==1.).all(), 'state system')
    need((P.diagonal()>0.).all() and not (P-np.diag(P.diagonal())).any(),'state Hessian')
    # States are r + T u. The adjoint is unique because L is unit triangular.
    rt = solve_triangular(L,np.column_stack((b,-A[:,nx:])),lower=True,unit_diagonal=True)
    r,T = rt[:,0],rt[:,1:]
    Q = P.diagonal()[:nx]
    H_error = norm(H-(T.T@(Q[:,None]*T)+P[nx:,nx:]))
    g_error = norm(g-(T.T@(Q*r+q[:nx])+q[nx:]))
    need(max(H_error,g_error)<1e-10, 'inconsistent elimination')
    u,z,active = solve_active(c)
    x = np.r_[r+T@u,u]
    y = solve_triangular(L.T,-(Q*x[:nx]+q[:nx]),unit_diagonal=True)
    reduced = dict(c,A=np.zeros((0,nu)),b=np.zeros(0))
    err_c = residuals(reduced,u,np.zeros(0),z)
    err_s = residuals(s,x,y,z)
    need(max(*err_s.values(),*err_c.values()) <= 1e-8, 'reference KKT')
    constant_s = float(.5*np.sum(q*q/P.diagonal()))
    constant_c = float(constant_s+.5*(Q*r)@r+q[:nx]@r)
    f = feasible_cost(c,u)
    J = f+constant_c
    need(abs(feasible_cost(s,x)+constant_s-J)<1.e-8, 'lifted cost')
    return dict(N=n, u=u.tolist(), X=x[:nx].tolist(), y=y.tolist(), z=z.tolist(),
                tight=active, sparse_residuals=err_s, condensed_residuals=err_c,
                hessian_error=H_error,gradient_error=g_error,f=f,J=J,
                constant_s=constant_s,constant_c=constant_c)


def assess(c,s,ref,x,form):
    """Use the recovered forces in one common cost for both input layouts."""
    n = ref['N']
    need(form in ('condensed','sparse'), 'layout')
    sparse = form=='sparse'
    need(np.isfinite(x).all() and x.shape==((25 if sparse else 12)*n,), 'return size')
    u = x[-12*n:]
    eq = norm(s['A']@x-s['b']) if sparse else 0.
    raw = norm(np.maximum(c['G']@u-c['h'],0.))
    V = max(eq/max(1.,norm(s['b'])),raw/max(1.,norm(c['h'])))
    delta = abs(feasible_cost(c,u)-ref['f'])
    D = delta/max(1.,abs(ref['f']))
    Jdist = delta/max(1.,abs(ref['J']))
    du = np.abs(u-ref['u'])
    local = norm(du[:12])
    valid = V<=1.e-7 and D<=1.e-6
    return dict(V=V, D=D, D_full=Jdist, eq=eq, ineq=raw,
                difference=delta,first_N=local,force_N=norm(du),
                quality=valid,first=valid and local<=.01,
                restored=V<=1.e-7 and Jdist<=1.e-6)
