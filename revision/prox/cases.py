"""Fixed v1 design for the condensed SRBD stopping-test diagnostic."""
import itertools
import numpy as np

HORIZONS = (10, 20, 30, 40)
SCALINGS = ("original", "unit_row", "row_and_rhs")
THRESHOLDS = ("default", "1e-6")
BACKENDS = ("dense", "sparse")
LOWER = -301.0  # Strictly redundant. See README for a direct derivation.


def design():
    for backend in BACKENDS:
        for scale, finite, eps in itertools.product(SCALINGS, (False, True), THRESHOLDS):
            yield dict(backend=backend, scale=scale, finite=finite,
                       eps=eps, ruiz=True, control=False)
        for eps in ("1e-5", "1e-9"):
            yield dict(backend=backend, scale="original", finite=False,
                       eps=eps, ruiz=True, control=False)
        for eps in THRESHOLDS:
            yield dict(backend=backend, scale="original", finite=False,
                       eps=eps, ruiz=False, control=False)
            yield dict(backend=backend, scale="original", finite=False,
                       eps=eps, ruiz=True, control=True)


def prepare_case(data, profile):
    C, u = data["C"], data["u"]
    if profile["control"]:
        # Tighten the first f_z upper bound below its lower bound.
        u = u.copy()
        if u[4] != 250.0 or u[5] != -5.0 or not np.array_equal(C[4], -C[5]):
            raise ValueError("Contradiction control no longer matches the normal-force rows.")
        u[4] = 4.0
    rn = np.linalg.norm(C, axis=1)
    options = {"original": np.ones_like(u), "unit_row": 1.0 / rn,
               "row_and_rhs": 1.0 / np.maximum(rn, np.abs(u))}
    d = options[profile["scale"]]
    return C * d[:, None], u * d, LOWER * d if profile["finite"] else None


def bytes_for(data, C, u, lower):
    arrays = [data["H"], data["g"], C, u] + ([] if lower is None else [lower])
    return b"".join(np.asarray(a, dtype=np.float64, order="C").tobytes() for a in arrays)


def witness(n):
    return np.tile([0., 0., 12 * 9.81 / 4.], 4 * n)
