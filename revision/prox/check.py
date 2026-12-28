"""Inspect ProxQP diagnostic recordings without loading the solver or its headers."""
from __future__ import annotations
import argparse
from collections import Counter
import gzip
from hashlib import sha256
import json
import math
from pathlib import Path
import sys

sys.dont_write_bytecode = True
import numpy as np
from cases import HORIZONS, design, prepare_case, witness, bytes_for
from prepare import PIN, digest


def require(ok, msg):
    if not ok:
        raise ValueError(msg)


def close(a, b, scale=1.0):
    return abs(a - b) <= 1.e-10 * max(1.e-10, abs(a), abs(b), scale)


def inf(v):
    return float(np.max(np.abs(v), initial=0.0))


def vector(t, key, size):
    a = np.asarray(t[key], dtype=float)
    require(a.shape == (size,) and np.all(np.isfinite(a)), f"Malformed {key}")
    return a


def inputs(d, ref, n):
    N = n * 12
    U, C, P = d["u"], d["C"], d["H"]
    require(P.shape == (N, N) and C.shape == (2*N, N), "Unexpected dimensions")
    require(np.array_equal(d["witness"], witness(n)), "Wrong witness")
    require(np.array_equal(U, np.tile([0., 0., 0., 0., 250., -5.], 4*n)), "Changed bounds")
    foot = np.array([[1, 0, -.6], [-1, 0, -.6], [0, 1, -.6], [0, -1, -.6],
                     [0, 0, 1], [0, 0, -1]])
    require(np.array_equal(C, np.kron(np.eye(4*n), foot)), "Changed force polytope")
    require(np.all(U - C @ d["witness"] > 0.), "Witness failed")
    x = vector(ref, "x", N)
    require(np.max(C @ x - U) <= 1e-9, "Infeasible reference")
    require(set(ref["kkt_residuals"]) == {"complementarity_inf", "dual_violation",
                                         "stationarity_inf", "equality_inf", "inequality_violation"},
            "Missing KKT checks")
    require(all(0 <= r <= 1e-9 for r in ref["kkt_residuals"].values()), "Reference KKT failed")
    require(close(float(0.5 * x @ P @ x + d["g"] @ x), ref["optimum"]), "Reference cost")


def diagnostic(t, C, u, l, w, eps, signed, control):
    """Rebuild both sides of the first (or triggering) test from the directional data."""
    n, m = len(w), len(u)
    s = vector(t, "dz_scaled", m)
    require(t["dy_scaled"] == [], "Condensed model has no equalities")
    require(t["nonzero"] == bool(inf(s)), "Wrong nonzero guard")
    scales = vector(t, "delta", n+m)
    c = float(t["c"])
    require(c > 0 and np.min(scales) > 0, "Nonpositive equilibration")
    us, ls = vector(t, "upper_scaled", m), vector(t, "lower_scaled", m)
    require(np.allclose(us, scales[n:] * u, rtol=1.e-10, atol=1.e-13), "Upper bound scale")
    if l is not None:
        require(np.allclose(ls, scales[n:] * l, rtol=1.e-10), "Lower bound scale")
    else:
        require(np.all(ls < -1.e10), "Unexpected sentinel for missing bounds")
    rec = dict(outer=t["outer"], inner_zero_based=t["inner_zero_based"],
               alpha=t["alpha"], index=t["index"], c=c, nonzero=t["nonzero"],
               decision=t["decision"], min_scale=float(scales.min()),
               max_scale=float(scales.max()), min_lower_scaled=float(ls.min()),
               max_lower_scaled=float(ls.max()), min_upper_scaled=float(us.min()),
               max_upper_scaled=float(us.max()), dy_scaled_inf=0.0, dz_scaled_inf=inf(s))
    if not t["nonzero"]:
        return rec
    z = vector(t, "dz", m)
    require(t["dy"] == [], "Condensed model has no equality multipliers")
    require(np.allclose(z, s * scales[n:] / c, rtol=1e-10, atol=1e-17), "Dual scaling mismatch")
    require(inf(z) > 0., "Vanishing unscaled direction")
    at, ct = vector(t, "ATdy", n), vector(t, "CTdz", n)
    for key, val in (("ATdy_scaled", at), ("CTdz_scaled", ct)):
        require(np.allclose(val, vector(t, key, n) / (c * scales[:n]),
                            rtol=1e-10, atol=1e-16), f"Residual scale {key}")
    # The array returned by negative_part contains signed, nonpositive values.
    pu = float(np.maximum(s, 0.) @ us)
    nl = float(np.minimum(s, 0.) @ ls)
    expected = pu + nl if signed else pu - nl
    threshold = eps * inf(z)
    r = inf(at + ct)
    actual = [float(t[k]) for k in ("lower_bound_1", "lower_bound_2", "upper_bound")]
    require(close(actual[0], expected, abs(pu) + abs(nl)), "Scalar bound test not reproduced")
    require(close(actual[1], r, r) and close(actual[2], threshold, threshold),
            "Norm test not reproduced")
    direct = C.T @ z
    r_direct = inf(direct)
    neg_count = int((z < 0).sum())
    # For absent l, even one negative component makes the mathematical support
    # infinite. Keep the finite sentinel calculation separate.
    true_support = None
    if l is not None or not neg_count:
        true_support = float(np.maximum(z, 0.) @ u)
        if l is not None:
            true_support += float(np.minimum(z, 0.) @ l)
    margin = float(np.min(u - C @ w))
    if l is not None:
        margin = min(margin, float(np.min(C @ w - l)))
    if not control:
        require(margin > 0., "Strict witness lost under equivalent transformation")
    w1 = float(np.linalg.norm(w, 1))
    floor = margin * float(np.linalg.norm(z, 1)) - w1 * r_direct
    if true_support is not None and not control:
        require(true_support >= floor - 1e-10 * max(1., abs(floor), abs(true_support)),
                "Inconsistent support and strict witness")
    rec.update(
        dy_inf=0., dz_inf=inf(z), negative_dz_count=neg_count,
        negative_dz_inf=inf(np.minimum(z, 0.)),
        atdy_inf=inf(at), ctdz_inf=inf(ct),
        lower_bound_1=actual[0], lower_bound_2=actual[1], upper_bound=actual[2],
        norm_pass=actual[1] <= actual[2], scalar_pass=actual[0] <= -actual[2],
        upper_term_scaled=pu, lower_term_scaled=nl,
        signed_support_scaled=pu + nl, sign_only_test=(actual[1] <= actual[2] and pu+nl <= -actual[2]),
        r_over_dz=actual[1] / inf(z), direct_r_over_dz=r_direct / inf(z),
        direct_r=r_direct, test_vector_error_inf=inf(at + ct - direct),
        exact_support_is_infinite=(true_support is None), support_in_input_units=true_support,
        strict_margin=(None if control else margin), witness_l1=w1,
        support_floor=(None if control else floor),
        support_floor_over_dz_if_norm_passes=(None if control else margin - w1 * eps),
    )
    return rec


def check_tests(record, version, p, mode, C, u, l, w):
    result, logs = record["result"], record["tests"]
    require(result["kind"] == "result" and result["version"] == version, "Version mismatch")
    require(result["mode"] == mode and result["backend"] == p["backend"], "Wrong binary")
    require(result["ruiz"] == p["ruiz"] and result["finite_lower"] == p["finite"], "Bad profile")
    lower_api = "finite" if p["finite"] else ("negative_infinity" if p["backend"] == "sparse" else "omitted")
    require(result["lower_api"] == lower_api, "Unexpected lower-bound representation")
    require(result["eps_primal_inf_default"] == 1e-4, "Unexpected shipped threshold")
    eps = 1e-4 if p["eps"] == "default" else float(p["eps"])
    require(eps == result["eps_primal_inf"] and result["eps_abs"] == 1e-5 and
            result["eps_rel"] == 0.0 and result["frequency"] == 1, "Unexpected tolerances")
    require(len(logs) == result["tests_logged"], "Test count")
    if mode == "clean":
        require(not logs, "Trace in unmodified run")
        return {}
    first, trigger = None, None
    for i, t in enumerate(logs, start=1):
        require(t["kind"] == "test" and t["index"] == i, "Incomplete trace")
        require(t["decision"] == (t["nonzero"] and t["lower_bound_2"] <= t["upper_bound"]
                                  and t["lower_bound_1"] <= -t["upper_bound"]), "Wrong predicate")
        if i == 1 or t["decision"]:
            diag = diagnostic(t, C, u, l, w, eps, mode == "signed", p["control"])
            if i == 1:
                first = diag
            if t["decision"]:
                require(trigger is None and i == len(logs), "Trigger should terminate the solve")
                trigger = diag
    require((trigger is not None) == (result["status"] == "primal_infeasible"), "Status disagrees")
    return dict(first=first, trigger=trigger)


def quality(data, ref, candidate, profile):
    # For an infeasibility status x may be a certificate direction. Never call
    # it a control solution or use its objective in an accuracy comparison.
    x = vector(candidate, "x", len(data["g"]))
    vector(candidate, "z", len(data["u"]))
    profile_u = data["u"].copy()
    if profile["control"]:
        profile_u[4] = 4.
    viol = max(0., float(np.max(data["C"] @ x - profile_u)))
    out = dict(returned_vector_max_violation=viol)
    if profile["control"] or candidate["status"] != "solved":
        return out
    obj = float(0.5 * x @ data["H"] @ x + data["g"] @ x)
    gap = abs(obj - ref["optimum"]) / max(1., abs(ref["optimum"]))
    out.update(objective=obj, objective_distance=gap, rel_violation=viol / 250.,
               control_error_inf=inf(x - ref["x"]),
               first_command_error_inf=inf(x[:12] - ref["x"][:12]),
               screen_pass=bool(gap <= 1e-6 and viol / 250. <= 1e-7))
    return out


def one_case(item, p, n, data, ref, meta):
    require(p == item["profile"], "Unexpected trial order or missing trial")
    C, u, l = prepare_case(data, p)
    require(item["input_sha256"] == sha256(bytes_for(data, C, u, l)).hexdigest(), "Input digest")
    version = meta["build"]["version"]
    out = dict(N=n, **p)
    for mode in ("clean", "trace", "signed"):
        summary = check_tests(item[mode], version, p, mode, C, u, l, data["witness"])
        if mode == "trace":
            out.update(summary)
        if mode == "signed":
            out["signed_first"] = summary["first"]
            out["signed_trigger"] = summary["trigger"]
    clean, observed, changed = (item[x]["result"] for x in ("clean", "trace", "signed"))
    require(all(clean[key] == observed[key] for key in clean if key not in ("mode", "tests_logged")),
            "Instrumentation changed the clean solve. Do not attribute this trace.")
    out.update(status=clean["status"], iterations=clean["iterations"],
               signed_status=changed["status"], signed_iterations=changed["iterations"],
               quality=quality(data, ref, clean, p), signed_quality=quality(data, ref, changed, p))
    if out["first"] is not None:
        a, b = item["trace"]["tests"][0], item["signed"]["tests"][0]
        out["identical_directions"] = all(a[k] == b[k] for k in a if k not in ("lower_bound_1", "decision"))
        require(out["identical_directions"], "Counterfactual changed first test inputs")
    if meta["python_control"] and p["ruiz"] and p["scale"] == "original" and not p["finite"]:
        w = item["wheel"]
        require(w["eps_primal_inf"] == clean["eps_primal_inf"], "Wheel threshold differs")
        out.update(wheel_status=w["status"], wheel_iterations=w["iterations"],
                   wheel_quality=quality(data, ref, w, p))
    return out


def analyse(root):
    meta = json.loads((root / "provenance.json").read_text())
    v = meta["build"]["version"]
    require(PIN[v] == meta["build"]["headers_sha256"], "Wrong wheel source")
    ns = meta["horizons"]
    require(ns and set(ns) <= set(HORIZONS) and len(set(ns)) == len(ns), "Bad horizons")
    expected = {"provenance.json"} | {f"n{n}.{s}" for n in ns for s in ("npz", "ref.json", "jsonl.gz")}
    hashes = json.loads((root / "hashes.json").read_text())
    require(set(hashes) == expected, "Unexpected hash manifest")
    require(all(digest(root / key) == val for key, val in hashes.items()), "Archive was changed")
    rows = []
    for n in ns:
        ref = json.loads((root / f"n{n}.ref.json").read_text())
        with np.load(root / f"n{n}.npz", allow_pickle=False) as npz:
            data = dict(npz)
        inputs(data, ref, n)
        with gzip.open(root / f"n{n}.jsonl.gz", "rt", encoding="utf-8") as f:
            for line, p in zip(f, design(), strict=True):
                rows.append(one_case(json.loads(line), p, n, data, ref, meta))
    base = [r for r in rows if r["scale"] == "original" and not r["finite"] and
            r["ruiz"] and r["eps"] == "default" and not r["control"]]
    feasible = [r for r in rows if not r["control"]]
    contradiction = [r for r in rows if r["control"]]
    return {
        "version": v, "horizons": ns, "complete_grid": sorted(ns) == list(HORIZONS),
        "recording_hash": digest(root / "hashes.json"), "profiles": len(rows),
        "clean_runs": len(rows), "tracing_controls_matching": len(rows),
        "signed_counterfactuals": len(rows),
        "python_controls": sum("wheel_status" in r for r in rows),
        "python_status_differences": sum("wheel_status" in r and r["wheel_status"] != r["status"] for r in rows),
        "feasible": dict(Counter(r["status"] for r in feasible)),
        "counterfactual_feasible": dict(Counter(r["signed_status"] for r in feasible)),
        "infeasible_control": dict(Counter(r["status"] for r in contradiction)),
        "counterfactual_infeasible_control": dict(Counter(r["signed_status"] for r in contradiction)),
        "baseline": base, "rows": rows,
    }


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("root", type=Path)
    args = ap.parse_args()
    result = analyse(args.root)
    archived = json.loads((args.root / "summary.json").read_text())
    compare(archived, result)
    print(json.dumps({k: v for k, v in result.items() if k not in ("baseline", "rows")}, indent=2))


def compare(a, b):
    if type(a) != type(b):
        raise ValueError(f"Type difference: {type(a)}, {type(b)}")
    if isinstance(a, dict):
        require(a.keys() == b.keys(), "Summary keys")
        for k in a:
            compare(a[k], b[k])
    elif isinstance(a, list):
        for left, right in zip(a, b, strict=True):
            compare(left, right)
    elif isinstance(a, float):
        require(math.isclose(a, b, abs_tol=1.e-10, rel_tol=1.e-9), "Summary numeric mismatch")
    else:
        require(a == b, "Summary mismatch")


if __name__ == "__main__":
    main()
