"""Offline audit of three complete, paired OSQP interface runs."""
import argparse
import hashlib
import json
import math
from pathlib import Path
import random

import numpy as np

from . import OPTIONS, CASES, PATHS, REPEATS, WARMUPS

COMPARISONS = (
    ("python_fresh", "cpp_fresh"),
    ("python_persistent", "cpp_persistent"),
    ("qpsolvers_csc", "cpp_fresh"),
    ("qpsolvers_dense", "cpp_fresh"),
    ("qpsolvers_dense", "qpsolvers_csc"),
)
DRAWS = 5000


def require(test, message):
    if not test:
        raise ValueError(message)


def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def check_record(x):
    require(x["schema"] == 1 and x["run"] in (0, 1, 2), "Invalid run identifier")
    require(x["timed"] is True and x["smoke"] is False, "Only full measured runs qualify")
    require((x["cycles"], x["warmups"]) == (REPEATS, WARMUPS), "Incorrect repeat counts")
    require(x["settings"] == OPTIONS, "Incorrect OSQP configuration")
    require(x["binary"]["shared_object_verified"] is True, "Missing shared library check")
    for source in ("__init__.py", "__main__.py", "bridge.cpp"):
        require(x["binary"]["sources"][source] == sha(Path(__file__).with_name(source)),
                f"Driver source mismatch: {source}")
    rng = random.Random(37851+x["run"])
    cases = list(CASES)
    rng.shuffle(cases)
    require([c["case"] for c in x["cases"]] == cases, "Case order or coverage changed")
    by_case = {}
    for c in x["cases"]:
        ref = c["reference"]
        require(len(ref["kkt_residuals"]) == 5 and all(0 <= z <= 1e-9
                for z in ref["kkt_residuals"].values()), "Invalid KKT reference")
        rounds = c["rounds"]
        require([r["index"] for r in rounds] == list(range(-WARMUPS, REPEATS)),
                "Missing, extra or duplicated round")
        checked = []
        for rd in rounds:
            order = list(PATHS)
            rng.shuffle(order)
            require([r["path"] for r in rd["rows"]] == order, "Incomplete or unpaired round")
            rows = {r["path"]: r for r in rd["rows"]}
            for name, r in rows.items():
                if r["ms"] is not None:
                    require(math.isfinite(r["ms"]) and r["ms"] > 0, "Invalid timing")
                if not r["ok"]:
                    require(not r.get("paired"), "Failed call marked paired")
                    continue
                err = abs(r["objective"]-ref["optimum"]) / max(1., abs(ref["optimum"]))
                require(r["ms"] is not None and r["status"] == 1 and r["iterations"] > 0
                        and err <= 1e-6 and abs(err-r["objective_error"]) <= 1e-15
                        and 0 <= r["rel_eq"] <= 1e-7 and 0 <= r["rel_ineq"] <= 1e-7
                        and 0 <= r["stationarity_inf"] < math.inf, "Quality status inconsistent")
                base = rows["cpp_persistent" if name.endswith("persistent") else "cpp_fresh"]
                if r["paired"]:
                    require(0 <= r["vector_error"] <= 1e-9 and base["ok"]
                            and (r["iterations"], r["polish"]) == (base["iterations"], base["polish"]),
                            "Inconsistent pairing")
            checked.append(rows)
        by_case[c["case"]] = (c, checked)
    return by_case


def estimate(a, b, seed):
    """Paired contrasts with runs as top-level clusters and rounds nested in runs."""
    require(a.shape == b.shape == (3, REPEATS), "Unmatched samples")
    rng = np.random.default_rng(seed)
    run = rng.integers(3, size=(DRAWS, 3, 1))
    rnd = rng.integers(REPEATS, size=(DRAWS, 3, REPEATS))

    def summarize(z):
        values = np.median(z[run, rnd], axis=(1, 2))
        return dict(median=float(np.median(z)), per_run_medians=np.median(z, axis=1).tolist(),
                    bootstrap95=np.quantile(values, [.025, .975]).tolist())

    return dict(pairs=int(a.size), paired_ratio=summarize(a/b), paired_delta_us=summarize(1000*(a-b)))


def analyze(dirs):
    files = [Path(d)/"interface.json" for d in dirs]
    entries = [(json.loads(p.read_bytes()), sha(p)) for p in files]
    entries.sort(key=lambda e: e[0]["run"])
    require([e["run"] for e, _ in entries] == [0, 1, 2], "Expected each of runs 0/1/2 once")
    data = [check_record(e) for e, _ in entries]
    first = entries[0][0]
    for e, _ in entries[1:]:
        for k in ("versions", "python", "cpu"):
            require(e[k] == first[k], f"Environment changed: {k}")
        for k in ("sha256", "headers", "compiler", "flags", "c_version"):
            require(e["binary"][k] == first["binary"][k], f"Native change: {k}")
    out = {}
    for i, name in enumerate(CASES):
        records = [batch[name] for batch in data]
        require(len({c["csc_sha256"] for c, _ in records}) == 1, "Changed CSC input")
        paths = {}
        times = {}
        for path in PATHS:
            calls = [[rd[path] for rd in rounds] for _, rounds in records]
            flat = [r for run in calls for r in run]
            passing = [r for r in flat if r.get("paired") and r["ok"]]
            valid = len(passing) == len(flat)
            observed = [r for run in calls for r in run[WARMUPS:]]
            row = dict(attempts=len(observed), warmups=len(flat)-len(observed),
                       quality_failures_including_warmup=sum(not r["ok"] for r in flat),
                       unpaired_including_failures=len(flat)-len(passing), reportable=valid)
            if valid:
                sample = np.asarray([[r["ms"] for r in run[WARMUPS:]] for run in calls])
                times[path] = sample
                row.update(median_ms=float(np.median(sample)),
                           run_median_ms=np.median(sample, axis=1).tolist(),
                           max_vector_error=max(r["vector_error"] for r in flat),
                           max_objective_error=max(r["objective_error"] for r in flat),
                           max_stationarity_inf=max(r["stationarity_inf"] for r in flat),
                           max_primal=max(max(r["rel_eq"], r["rel_ineq"]) for r in flat))
            paths[path] = row
        comparisons = {}
        for a, b in COMPARISONS:
            label = f"{a}_over_{b}"
            comparisons[label] = (estimate(times[a], times[b], 902173+i)
                                  if a in times and b in times else None)
        out[name] = dict(paths=paths, comparisons=comparisons)
    return dict(backend="osqp", shared_sha256=first["binary"]["sha256"],
                versions=first["versions"], input_sha256=[d for _, d in entries],
                bootstrap_draws=DRAWS, estimand="median of within-round ratios and differences",
                cases=out)


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("runs", type=Path, nargs=3)
    print(json.dumps(analyze(ap.parse_args().runs), indent=2, allow_nan=False))
