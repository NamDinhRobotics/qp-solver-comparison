"""Shared design constants and numerical checks. Offline code needs only NumPy."""
from pathlib import Path
import hashlib
import numpy as np

FEET = ('FL', 'FR', 'RL', 'RR')
# Every change removes or adds one foot. Both trot diagonals are exercised.
SUPPORT = ('0123', '013', '03', '023', '0123', '012', '12', '123', '0123')
# Target in free-flyer tangent order, linear (m/s²), then angular (rad/s²).
POSES = {
    'nominal': (0.80, -1.60, None),
    'crouched': (1.35, -2.55, None),
    'tall': (0.57, -1.14, (1.5, 0.5, 0.0, 0.0, -0.2, 0.1)),
    'loaded': (1.05, -2.10, (5.0, -2.5, 0.75, 0.2, 0.5, 0.0)),
}
CASES = {'controls': ['synthetic', 'fixed_nominal', 'fixed_crouched']}
for pose in POSES:
    CASES[pose] = [f'{pose}_{code}' for code in SUPPORT]

GO2_HASH = '7d19fe48e2e689ee1a032ab99f2a4a8b671d87e73de48d3e65811682a5b48b9e'
FIELDS = ('P', 'q', 'G', 'h', 'A', 'b')
WARMUPS, REPEATS = 2, 15
FEASIBILITY, GAP = 1e-7, 1e-6


def digest(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def reference_metrics(d, x, y, z):
    P, q, G, h, A, b = [d[k] for k in FIELDS]
    v = G @ x - h
    return {
        'primal_eq': float(np.abs(A @ x - b).max()),
        'primal_ineq': float(v.clip(min=0).max()),
        'stationarity': float(np.abs(P @ x + q + G.T @ z + A.T @ y).max()),
        'dual_ineq': float((-z).clip(min=0).max()),
        'complementarity': float(np.abs(z * v).max()),
    }


def objective(d, x):
    return float(0.5 * x @ (d['P'] @ x) + d['q'] @ x)


def score(d, x, ref):
    """External screen and physical diagnostics after each timed call."""
    if x.shape != d['q'].shape or not np.isfinite(x).all():
        raise ValueError('invalid returned vector')
    n = len(x) - 18
    v = d['G'] @ x - d['h']
    eq = d['A'] @ x - d['b']
    eqerr = float(np.abs(eq).max() / max(1., np.abs(d['b']).max()))
    ineqerr = float(max(0., v.max()) / max(1., np.abs(d['h']).max()))
    value = objective(d, x)
    gap = abs(value - ref['objective']) / max(1., abs(ref['objective']))
    return dict(
        cost=value, relative_gap=gap, normalized_equality=eqerr,
        normalized_inequality=ineqerr,
        force_linf_N=float(np.abs(x[18:] - np.asarray(ref['x'])[18:]).max()),
        normal_sum_N=float(x[20::3].sum()),
        normal_min_N=float(x[20::3].min()),
        contact_acceleration_linf=float(np.abs(eq[6:]).max()),
        contact_bound_excess_N=float(v[:2*n].clip(min=0).max()),
        torque_excess_Nm=float(v[2*n:].clip(min=0).max()),
        quality_pass=bool(max(eqerr, ineqerr) <= FEASIBILITY and gap <= GAP))
