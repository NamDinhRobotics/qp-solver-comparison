"""Reconstruct the first semismooth Newton step from recorded MPC inputs only.

This independent linear algebra check uses no solver library or timings.
See README.md for the signed friction-row relation.
"""
from __future__ import annotations
import argparse
import gzip
import json
from pathlib import Path
import sys

sys.dont_write_bytecode = True
import numpy as np
from cases import prepare_case
from check import inf, require, vector
from verify import verify

RHO = 1.e-6
MU = 0.1


def matvec(A, x):
    return np.einsum("ij,j->i", A, x)


def newton(H, g, C, U, L):
    """Use the equality-only initial point, then solve one augmented KKT system."""
    n = len(g)
    R = H + RHO * np.eye(n)
    x0 = np.linalg.solve(R, -g)
    gap = matvec(C, x0)
    upper, lower = gap >= U, gap <= L
    require(not np.any(upper & lower), "The input contains fixed or contradictory rows")
    active = upper | lower
    idx = np.flatnonzero(active)
    B = C[idx]
    K = np.block([[R, B.T], [B, -MU * np.eye(len(idx))]])
    b = np.where(upper, U, L)
    rhs = np.r_[-matvec(H, x0) - g, (b - gap)[idx]]
    dw = np.linalg.solve(K, rhs)
    s = np.zeros(len(U))
    s[idx] = dw[n:]
    return x0, s, upper, lower, min(float(np.min(abs(gap-U))), float(np.min(abs(gap-L))))


def friction_relations(upper, S, s, x):
    """At one contact, C_{a+} + C_{a-} - 1.2 C_{low} = 0 for a in {x,y}."""
    records = []
    for contact, active in enumerate(upper.reshape(-1, 6)):
        if not active[5]:
            continue
        for label, i in (("x", 0), ("y", 2)):
            if not (active[i] and active[i+1]):
                continue
            j = 6*contact + np.array([i, i+1, 5])
            values = s[j] / S[j]
            # The original three upper bounds are 0, 0 and -5.
            combination = float(values[0] + values[1] - 1.2 * values[2])
            records.append({
                "stage_zero_based": contact // 4, "foot_zero_based": contact % 4,
                "axis": label, "x0_contact": x[3*contact:3*contact+3].tolist(),
                "effective_row_scales": S[j].tolist(), "dz_scaled": s[j].tolist(),
                "combination": combination,
                "relation_error": abs(combination + 6./MU),
            })
    return records


def inspect_case(data, trial, N):
    p = trial["profile"]
    t = trial["trace"]["tests"][0]
    require(t["outer"] == 1 and t["inner_zero_based"] == 0 and t["nonzero"],
            "Expected a nonzero first direction")
    C, _, _ = prepare_case(data, p)
    n, m = len(data["g"]), len(C)
    delta = vector(t, "delta", n + m)
    D, E, c = delta[:n], delta[n:], t["c"]
    # C has already been multiplied by the profile's row factors.
    F = np.linalg.norm(C, axis=1) / np.linalg.norm(data["C"], axis=1)
    S = F * E
    Hs = c * D[:, None] * data["H"] * D[None, :]
    gs = c * D * data["g"]
    Cs = E[:, None] * C * D[None, :]
    U, L = vector(t, "upper_scaled", m), vector(t, "lower_scaled", m)
    x0, predicted, up, lo, distance = newton(Hs, gs, Cs, U, L)
    s = vector(t, "dz_scaled", m)
    triples = friction_relations(up, S, s, D*x0)
    return {
        "N": N, "backend": p["backend"], "scale": p["scale"],
        "ruiz": p["ruiz"], "finite": p["finite"],
        "decision": t["decision"], "initial_upper_active": int(up.sum()),
        "initial_lower_active": int(lo.sum()), "distance_to_switch": distance,
        "direction_error_inf": inf(predicted-s),
        "predicted_Ct_dz_inf": inf(matvec(C.T, E*predicted/c)),
        "observed_Ct_dz_inf": float(t["lower_bound_2"]),
        "effective_row_scale_deviation": inf(S-1.),
        "triples": triples,
    }


def summarize(root, full=False):
    verified, _ = verify(root)
    selected = []
    for N in verified["horizons"]:
        with np.load(root / f"n{N}.npz", allow_pickle=False) as f:
            data = dict(f)
        with gzip.open(root / f"n{N}.jsonl.gz", "rt", encoding="utf-8") as stream:
            for line in stream:
                trial = json.loads(line)
                p = trial["profile"]
                if not p["control"] and p["eps"] == "default":
                    selected.append(inspect_case(data, trial, N))
    require(len(selected) == len(verified["horizons"])*14, "Incomplete first-step design")
    baseline = [r for r in selected if r["scale"] == "original" and r["ruiz"] and not r["finite"]]
    triples = [t for r in selected for t in r["triples"]]
    return {
        "version": verified["version"], "recording_hash": verified["recording_hash"],
        "rho": RHO, "mu_in": MU, "profiles": len(selected),
        "worst_direction_error_inf": max(r["direction_error_inf"] for r in selected),
        "smallest_distance_to_switch": min(r["distance_to_switch"] for r in selected),
        "profiles_with_active_triples": sum(bool(r["triples"]) for r in selected),
        "active_triples": len(triples),
        "worst_relation_error": max((t["relation_error"] for t in triples), default=None),
        "baseline": baseline, **({"all_profiles": selected} if full else {}),
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("mpc", type=Path, nargs="+")
    parser.add_argument("--full", action="store_true")
    args = parser.parse_args()
    print(json.dumps([summarize(root, args.full) for root in args.mpc],
                     allow_nan=False, indent=2))


if __name__ == "__main__":
    main()
