"""Lifted and Riccati feedback laws, plus two sampled plants with an input switch."""
import numpy as np
from scipy.linalg import cho_factor, cho_solve, expm

from warmstart_controlled import _condensing
from revision.closed_loop import audit
from revision.closed_loop.audit import C, H, Q, R, FOOT, need, norm
from revision.closed_loop.model import DESIRED, DT, HOVER, INERTIA, MASS

PLANTS = ('euler', 'zoh')


def riccati(A, B, n):
    """No cost beyond the last predicted state. Keep the gravity coordinate."""
    P, p = np.zeros_like(Q), np.zeros(13)
    for _ in range(n):
        W, w = Q+P, p-Q @ DESIRED
        law = np.linalg.solve(R + B.T @ W @ B, -B.T @ np.column_stack((W @ A,w)))
        P = A.T @ W @ (A + B @ law[:,:13])
        p = A.T @ (w + W @ B @ law[:,13])
    return law


def controller(n):
    """Return U = blocks @ [x_physical, 1], and the independent first law."""
    need(type(n) is int and n>0, 'horizon')
    A, B, S, T, weights = _condensing(n, DT)
    F, L = audit.independent_model()
    need(norm(A-F)<1.e-12 and norm(B-L)<1.e-12 and
         np.array_equal(weights,np.kron(np.eye(n),Q)), 'Euler design mismatch')
    W = T.T @ weights
    Hessian = W @ T + np.kron(np.eye(n),R)
    linear = W @ np.column_stack((S,-np.tile(DESIRED,n)))
    lifted = cho_solve(cho_factor(Hessian), -linear)
    dp = riccati(F,L,n)
    if n==audit.HORIZON:
        K, c = audit.riccati(F,L)
        need(norm(dp-np.column_stack((K,c)))<1.e-8, 'standing Riccati recurrence')
    error = norm(lifted[:12]-dp)
    residual = norm(Hessian @ lifted + linear)
    need(error<2.e-6 and residual<1.e-7, 'condensed/Riccati check')

    def physical(v):
        return np.column_stack((v[:,:12],v[:,12]*DESIRED[12]+v[:,13]))
    return physical(lifted), physical(dp), dict(max_gain_or_offset_error=error,
                                               lifted_stationarity=residual)


def acceleration():
    """Map four forces to angular and linear accelerations at zero yaw."""
    basis = np.eye(12).reshape(12,4,3)
    angular = np.cross(FOOT,basis).sum(axis=1)/INERTIA
    linear = basis.sum(axis=1)/MASS
    return np.column_stack((angular,linear)).T


def analytic(plant, delay):
    """For seconds d return F, B_old, B_new, g for the physical state."""
    need(plant in PLANTS and 0. <= delay <= DT, 'plant or delay')
    d, T, D = delay, DT, acceleration()
    F = np.eye(12)
    F[:6,6:] = T*np.eye(6)
    # Euler averages the two forces for one forward step. With exact holds,
    # integrate the acceleration twice for the six position-like coordinates.
    exact = plant=='zoh'
    old = np.vstack(((d*(T-.5*d) if exact else 0.)*D, d*D))
    new = np.vstack(((.5*(T-d)**2 if exact else 0.)*D, (T-d)*D))
    gravity = np.zeros(12)
    gravity[11] = T*DESIRED[12]
    if exact:
        gravity[5] = .5*T*T*DESIRED[12]
    return F, old, new, gravity


def reference(plant, delay, A, B):
    """Independent construction from the standing single-step balance."""
    need(plant in PLANTS and 0. <= delay <= DT, 'plant or delay')
    if plant=='euler':
        a = delay/DT
        M, old, new = A, a*B, (1.-a)*B
    else:
        # 13 physical-plus-gravity entries followed by 12 constant force entries.
        generator = np.zeros((25,25))
        generator[:13,:13] = (A-np.eye(13))/DT
        generator[:13,13:] = B/DT
        first = expm(generator*delay)
        last = expm(generator*(DT-delay))
        M = last[:13,:13] @ first[:13,:13]
        old = last[:13,:13] @ first[:13,13:]
        new = last[:13,13:]
    return M[:12,:12],old[:12],new[:12],M[:12,12]*DESIRED[12]


def augmented(parts, law):
    """One sample maps [x, previous input] to [next x, new input]."""
    F, old, new, gravity = parts
    need(F.shape==old.shape==new.shape==(12,12) and gravity.shape==(12,)
         and law.shape==(12,13), 'sample dimensions')
    K, c = law[:,:12],law[:,12]
    M = np.block([[F+new @ K,old],[K,np.zeros((12,12))]])
    bias = np.r_[gravity+new @ c,c]
    need(M.shape==(24,24) and bias.shape==(24,), 'augmented dimensions')
    return M, bias


def fixed_point(plant, blocks, law):
    """Constant force makes the equilibrium independent of the switch time."""
    F, _, B, gravity = analytic(plant,0.)
    K, c = law[:,:12],law[:,12]
    x = np.linalg.solve(np.eye(12)-F-B @ K, gravity+B @ c)
    u = K @ x+c
    plan = (blocks @ np.r_[x,1.]).reshape(-1,12)
    slack = float(np.min(H-plan @ C.T))
    f = plan.reshape(-1,4,3)
    circular = float(np.min(.6*f[:,:,2]-np.hypot(f[:,:,0],f[:,:,1])))
    need(slack>1.e-6 and circular>1.e-6 and norm(plan[0]-u)<1.e-6 and
         norm(u-HOVER)<1.e-6 and norm(x[6:])<1.e-8, 'interior standing equilibrium')
    return np.r_[x,u], dict(state=x.tolist(), force_N=u.tolist(), min_slack_N=slack,
                            min_circle_margin_N=circular, first_force_error_N=norm(plan[0]-u))
