"""Re-evaluate final archived qpOASES objectives and supply numerical KKT checks.

The active-set suggestion is refined by a separate linear solve. All five
optimality residuals are checked explicitly. This is a floating-point diagnostic.
Run python reference_qp.py for the frozen hot-start audit. No timing is taken.
"""

import json
from pathlib import Path
import sys

sys.dont_write_bytecode = True
import clarabel
import numpy as np
import scipy
import scipy.sparse as sp

ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT))
import problems
from archive_sensitivity import archived

# Baseline c0fefbe, run_all.sh:45 and cpp_bench.cpp:185-187. r starts at 0 and includes warmups.
REPS, WARMUPS = 100, 3
LAST = REPS + WARMUPS - 1
TOL = 1e-9


def solve(data, g, *, with_primal=False):
    P, G, h = data["P_dense"], data["G_dense"], data["h"]
    n = len(g)
    A = data.get("A_dense", np.empty((0, n)))
    b = data["b"] if len(A) else np.empty(0)
    np.linalg.cholesky(P)  # positive definite Hessian
    cones = [clarabel.ZeroConeT(len(b))] if len(b) else []
    cones.append(clarabel.NonnegativeConeT(len(h)))
    settings = clarabel.DefaultSettings()
    settings.verbose = False
    settings.tol_gap_abs = settings.tol_gap_rel = settings.tol_feas = 1e-11
    result = clarabel.DefaultSolver(
        sp.triu(sp.csc_matrix(P), format="csc"), g,
        sp.csc_matrix(np.vstack([A, G])), np.r_[b, h], cones, settings
    ).solve()
    if str(result.status) not in ("Solved", "AlmostSolved"):
        raise RuntimeError(f"Clarabel seed failed: {result.status}")
    active = np.flatnonzero(np.asarray(result.s)[len(b):] < 1e-5).tolist()
    for _ in range(100):
        C = np.vstack([A, G[active]])
        rhs = np.r_[b, h[active]]
        K = np.block([[P, C.T], [C, np.zeros((len(C), len(C)))]])
        v = np.linalg.solve(K, np.r_[-g, rhs])
        x, y = v[:n], v[n:]
        z = y[len(b):]
        violation = G @ x - h
        if z.size and z.min() < -1e-10:
            del active[int(z.argmin())]
        elif violation.max() > 1e-10:
            active.append(int(violation.argmax()))
        else:
            break
    else:
        raise RuntimeError("Active-set refinement did not converge")

    multipliers = np.zeros(len(h))
    multipliers[active] = z
    residuals = {
        "equality_inf": float(np.max(np.abs(A @ x - b), initial=0.0)),
        "inequality_violation": float(np.maximum(violation, 0).max()),
        "stationarity_inf": float(np.abs(P @ x + g + C.T @ y).max()),
        "dual_violation": float(np.maximum(-multipliers, 0).max()),
        "complementarity_inf": float(np.abs(multipliers * violation).max()),
    }
    if not all(np.isfinite(r) and r <= TOL for r in residuals.values()):
        raise RuntimeError(f"KKT checks failed: {residuals}")
    quadratic = 0.5 * x @ P @ x
    return {
        **({"x": x.tolist()} if with_primal else {}),
        "active_inequalities": len(active),
        "minimum_active_multiplier": float(z.min()) if z.size else None,
        "kkt_residuals": residuals,
        "optimum": float(quadratic + g @ x),
        "original_objective_at_solution": float(quadratic + data["q"] @ x),
    }


def main():
    records = archived(ROOT / "cpp_results.json", "cpp_results.json")
    rows = {(r["instance"], r["solver"]): r for r in records}
    checks = []
    for horizon in (10, 20, 30, 40, None):
        data = (problems.srbd_mpc(horizon=horizon, form="condensed", seed=0)
                if horizon else problems.wbc_id(seed=0))
        name, q = data["meta"]["name"], data["q"]
        g = q * (1 + 1e-3 * np.sin(0.1 * LAST + np.arange(len(q))))
        item = {"instance": name}
        for label, linear, suffix in (("cold", q, ""), ("last_hot", g, "_hotstart")):
            check = solve(data, linear)
            saved = {}
            for variant in ("qpOASES", "qpOASES_mpc"):
                row = rows[name, variant + suffix]
                value = row["objective"]
                # cpp_bench.cpp:220 uses ten significant digits.
                saved[variant + suffix] = {
                    "objective": value,
                    "n_ok": row["n_ok"],
                    "matches_optimum_10g": value == float(format(check["optimum"], ".10g")),
                    "matches_original_objective_10g": (
                        value == float(format(check["original_objective_at_solution"], ".10g"))
                    ),
                }
            item[label] = {**check, "published": saved}
        checks.append(item)
    print(json.dumps({
        "versions": {"numpy": np.__version__, "scipy": scipy.__version__,
                     "clarabel": clarabel.__version__},
        "seed": 0, "repetitions": REPS, "warmups": WARMUPS, "last_r": LAST,
        "hot_linear_term": "g[i] = q[i] * (1 + 0.001 * sin(0.1 * last_r + i))",
        "absolute_kkt_tolerance": TOL,
        "scope": "Independent solutions for the original and last perturbed QPs only.",
        "checks": checks,
    }, indent=2, allow_nan=False))


if __name__ == "__main__":
    main()
