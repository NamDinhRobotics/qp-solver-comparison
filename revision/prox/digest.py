"""Compact, independently checked cross-version output. Print JSON to stdout."""
from __future__ import annotations
import argparse
from collections import Counter, defaultdict
import gzip
import json
from pathlib import Path
import sys

sys.dont_write_bytecode = True
from check import compare, require
from verify import verify
from scalar import analyse as scalar_analysis


def counts(rows):
    first = [r["first"] for r in rows if r["first"] is not None and r["first"]["decision"]]
    return {
        "n": len(rows),
        "status": dict(Counter(r["status"] for r in rows)),
        "first_trigger": len(first),
        "first_trigger_with_negative_dz": sum(t["negative_dz_count"] > 0 for t in first),
        "first_trigger_rejected_by_support_sign": sum(not t["sign_only_test"] for t in first),
        "signed_status": dict(Counter(r["signed_status"] for r in rows)),
        "clean_screen_pass": sum(r["quality"].get("screen_pass", False) for r in rows),
        "signed_screen_pass": sum(r["signed_quality"].get("screen_pass", False) for r in rows),
        "wheel_status": dict(Counter(r["wheel_status"] for r in rows if "wheel_status" in r)),
    }


def describe(root):
    result, _ = verify(root)
    require(result["complete_grid"], "The digest requires the full grid")
    grouped = defaultdict(list)
    keys = ("N", "backend", "status", "iterations", "signed_status", "signed_iterations",
            "wheel_status", "wheel_iterations")
    terms = ("outer", "inner_zero_based", "dz_inf", "negative_dz_count", "lower_bound_1",
             "lower_bound_2", "upper_bound", "r_over_dz", "direct_r_over_dz",
             "negative_dz_inf", "signed_support_scaled", "support_floor_over_dz_if_norm_passes")
    baseline = []
    for r in result["baseline"]:
        rec = {k: r.get(k) for k in keys}
        rec.update({name: r["first"].get(name) if r["first"] else None for name in terms})
        rec["signed_screen_pass"] = r["signed_quality"].get("screen_pass", False)
        baseline.append(rec)
    for r in result["rows"]:
        label = "/".join((r["backend"], r["scale"], "finite" if r["finite"] else "one-sided",
                          r["eps"], "Ruiz" if r["ruiz"] else "identity",
                          "contradiction" if r["control"] else "feasible"))
        grouped[label].append(r)
    return {"version": result["version"], "recording_hash": result["recording_hash"],
            "baseline": baseline, "baseline_counts": counts(result["baseline"]),
            "feasible": counts([r for r in result["rows"] if not r["control"]]),
            "contradiction": counts([r for r in result["rows"] if r["control"]]),
            "by_condition": {k: counts(v) for k, v in grouped.items()}}, result["rows"]


def input_hashes(root):
    records = []
    for p in sorted(root.glob("n*.jsonl.gz")):
        with gzip.open(p, "rt", encoding="utf-8") as f:
            for line in f:
                trial = json.loads(line)
                records.append((p.name, trial["profile"], trial["input_sha256"]))
    return records


def summarize(paths, scalars):
    baseline, a = describe(paths[0])
    comparison, b = describe(paths[1])
    require(baseline["version"] == "0.8.2" and comparison["version"] == "0.8.4",
            "Expected the 0.8.2 and 0.8.4 recordings in that order.")
    require(input_hashes(paths[0]) == input_hashes(paths[1]), "MPC inputs differ")
    pairs = sorted(zip(a, b, strict=True), key=lambda pair: pair[0]["N"])
    for x, y in pairs:
        for k in ("N", "control", "backend", "scale", "finite", "ruiz", "eps"):
            require(x[k] == y[k], f"Ordering mismatch in {k}")
    result = {
        "same_mpc_inputs": True,
        "changed_status": sum(x["status"] != y["status"] for x, y in pairs),
        "changed_iteration_count": sum(x["iterations"] != y["iterations"] for x, y in pairs),
        "changed_first_decision": sum((x["first"] or {}).get("decision") !=
                                      (y["first"] or {}).get("decision") for x, y in pairs),
        "mpc": [baseline, comparison],
    }
    if scalars:
        result["scalar"] = []
        for v, root in zip(("0.8.2", "0.8.4"), scalars, strict=True):
            d = scalar_analysis(root)
            require(d["version"] == v, "Wrong scalar version")
            compare(json.loads((root / "summary.json").read_text()), d)
            result["scalar"].append({
                "version": v, "prediction": d["predicted"],
                "cases": [{k: x.get(k) for k in ("profile", "clean", "signed", "wheel",
                                                 "matches_prediction", "direction_prediction_inf_error")}
                          for x in d["cases"]],
            })
    return result


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("mpc", nargs=2, type=Path)
    p.add_argument("--scalar", nargs=2, type=Path)
    args = p.parse_args()
    print(json.dumps(summarize(args.mpc, args.scalar), allow_nan=False, indent=2))


if __name__ == "__main__":
    main()
