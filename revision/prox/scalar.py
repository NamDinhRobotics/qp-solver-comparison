"""Minimal scalar control for the signed lower-bound test. No timing is taken."""
from __future__ import annotations
import argparse
from hashlib import sha256
import json
from pathlib import Path
import sys

sys.dont_write_bytecode = True
import numpy as np
from cases import bytes_for, BACKENDS, THRESHOLDS
from check import check_tests, compare, require
from prepare import digest, PIN

HERE = Path(__file__).resolve().parent
H, MU, RHO = 1.e-4, 1.e-1, 1.e-6


def scenarios():
    for backend in BACKENDS:
        for count in (1, 2):
            for eps in THRESHOLDS:
                yield dict(backend=backend, finite=True, scale="original", eps=eps,
                           ruiz=True, control=False, rows=count)


def inputs(profile):
    rows = profile["rows"]
    return (dict(H=np.array([[H]]), g=np.zeros(1)), np.ones((rows, 1)),
            np.array([-1., -2.])[-rows:], np.full(rows, -3.), np.array([-2.5]))


def prediction():
    """Ideal arithmetic for the first full Newton direction, before line search."""
    t = (H + RHO) * MU
    d = MU * (2. + t)
    dz = np.array([t - 1., 1. + 2.*t]) / d
    return dict(t=t, dx=-3. / (2. + t), dz=dz.tolist(),
                norm_residual=3.*t / d, norm_ratio=3.*t / (1. + 2.*t),
                shipped_scalar=(-5. - t) / d, box_support=(1. - 7.*t) / d)


def inspect_result(result, C, u, lo):
    rec = {k: result[k] for k in ("status", "iterations")}
    if result["status"] != "solved":
        return rec
    x = float(result["x"][0])
    z = np.array(result["z"])
    residual = C[:, 0] * x
    # Compare primal objective, stationarity AND bound complementarity.
    # A nonnegative status alone does not establish optimality.
    rec.update(x=x, abs_solution_error=abs(x + 2.),
               objective_error=0.5 * H * (x*x - 4.),
               violation=max(0., float(np.max(residual-u)), float(np.max(lo-residual))),
               stationarity=abs(H*x + float(np.sum(z))),
               complementarity=max(float(np.max(np.abs(np.maximum(0., z)*(residual-u)))),
                                   float(np.max(np.abs(np.minimum(0., z)*(residual-lo))))))
    return rec


def analyse(path):
    raw = json.loads((path / "scalar.json").read_text())
    version = raw["build"]["version"]
    require(PIN[version] == raw["build"]["headers_sha256"], "Unknown header checksum")
    pred = prediction()
    rows = []
    for item, p in zip(raw["cases"], scenarios(), strict=True):
        require(p == item["profile"], "Profile mismatch")
        data, C, u, lo, w = inputs(p)
        require(np.all(lo < C@w) and np.all(C@w < u), "No strict witness")
        require(item["input_sha256"] == sha256(bytes_for(data, C, u, lo)).hexdigest(),
                "Input digest mismatch")
        out = dict(profile=p)
        for name in ("clean", "trace", "signed"):
            test = check_tests(item[name], version, p, name, C, u, lo, w)
            out[name] = inspect_result(item[name]["result"], C, u, lo)
            if name == "trace":
                out["first"] = test["first"]
            elif name == "signed":
                out["first_signed"] = test["first"]
        clean = item["clean"]["result"]
        require(all(clean[k] == item["trace"]["result"][k] for k in clean
                    if k not in ("tests_logged", "mode")), "Passive trace changed answer")
        if raw["wheel_control"]:
            out["wheel"] = inspect_result(item["wheel"], C, u, lo)
        if p["rows"] == 2:
            first = item["trace"]["tests"][0]
            alt = item["signed"]["tests"][0]
            require(all(first[k] == alt[k] for k in first if k not in ("lower_bound_1", "decision")),
                    "Different first directions")
            require(first["outer"] == 1 and first["inner_zero_based"] == 0, "Missing first check")
            out["direction_prediction_inf_error"] = float(np.max(np.abs(np.array(first["dz"]) - pred["dz"])))
            out["matches_prediction"] = (out["direction_prediction_inf_error"] < 1.e-7 and
                                         abs(first["lower_bound_1"]-pred["shipped_scalar"]) < 1.e-6 and
                                         abs(alt["lower_bound_1"]-pred["box_support"]) < 1.e-6 and
                                         abs(first["lower_bound_2"]-pred["norm_residual"]) < 1.e-7)
        rows.append(out)
    return dict(version=version, recording_sha256=digest(path / "scalar.json"),
                objective_hessian=H, minimizer=-2., strict_witness=-2.5,
                predicted_rho=RHO, predicted_mu_in=MU, predicted=pred, cases=rows)


def create(build, wheel, dest):
    from run import execute, import_wheel, wheel_control, dump
    meta = json.loads((build / "build.json").read_text())
    require(PIN[meta["version"]] == meta["headers_sha256"], "Wrong wheel header tree")
    for loc, entries in ((build, meta["binaries"]), (HERE, meta["build_inputs"])):
        for n, expected in entries.items():
            require(digest(loc/n) == expected, f"Changed {n}")
    module = import_wheel(wheel, meta["version"]) if wheel else None
    dest.mkdir(parents=True, exist_ok=False)
    records = []
    for p in scenarios():
        data, C, u, lo, _ = inputs(p)
        blob = bytes_for(data, C, u, lo)
        record = dict(profile=p, input_sha256=sha256(blob).hexdigest())
        for mode in ("clean", "trace", "signed"):
            record[mode] = execute(build, p, blob, 1, len(u), mode)
        if module:
            record["wheel"] = wheel_control(module, data, p, C, u, lo)
        records.append(record)
    dump(dest / "scalar.json", dict(build=meta, wheel_control=bool(module), cases=records,
                                    sources={s: digest(HERE/s) for s in
                                             ("run.py", "scalar.py", "cases.py", "check.py")}))
    summary = analyse(dest)
    dump(dest / "summary.json", summary)
    return summary


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("build", nargs="?", type=Path)
    p.add_argument("--wheel-root", type=Path)
    goal = p.add_mutually_exclusive_group(required=True)
    goal.add_argument("--check", type=Path)
    goal.add_argument("--out", type=Path)
    args = p.parse_args()
    if args.check:
        result = analyse(args.check)
        compare(json.loads((args.check/"summary.json").read_text()), result)
    elif args.build:
        result = create(args.build.resolve(), args.wheel_root, args.out.resolve())
    else:
        p.error("A build directory is required for new observations")
    for row in result["cases"]:
        profile = row["profile"]
        print(profile["backend"], profile["rows"], profile["eps"],
              row["clean"]["status"], row["signed"]["status"], row.get("matches_prediction"))


if __name__ == "__main__":
    main()
