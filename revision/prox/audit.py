"""Check the ProxQP manuscript numbers directly against both recording sets."""
from __future__ import annotations
import argparse
import json
from pathlib import Path
import platform
import sys

sys.dont_write_bytecode = True
import numpy as np
from check import require, inf
from digest import summarize as cross_version
from first_step import matvec, summarize as directions
from prepare import digest
from verify import verify

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]


def read(path):
    return json.loads(path.read_text())


def save(path, data):
    with path.open("x") as f:
        json.dump(data, f, indent=2, sort_keys=True, allow_nan=False)
        f.write("\n")


def check_sources(mpc, scalar):
    meta = read(mpc / "provenance.json")
    toy = read(scalar / "scalar.json")
    require(toy["build"] == meta["build"], "Scalar and MPC controls used different binaries")
    for base, hashes in ((HERE, meta["build"]["build_inputs"]), (ROOT, meta["sources"]),
                         (HERE, toy["sources"])):
        for file, checksum in hashes.items():
            require(digest(base/file) == checksum, f"Recorded source differs: {file}")
    require(meta["python_control"] == meta["build"]["version"] and toy["wheel_control"],
            "Python wheel control is missing")
    return {"compiler": meta["build"]["compiler"], "python": meta["python"],
            "python_extension": meta["python_extension"], "versions": meta["versions"],
            "scalar_sha256": digest(scalar/"scalar.json")}


def kkt(root, N):
    """Recover multipliers independently, without reusing Clarabel's active set."""
    with np.load(root/f"n{N}.npz", allow_pickle=False) as f:
        H, C, u, g = (f[k] for k in ("H", "C", "u", "g"))
    ref = read(root/f"n{N}.ref.json")
    x = np.array(ref["x"])
    require(np.array_equal(H, H.T), "Non-symmetric Hessian")
    np.linalg.cholesky(H)
    grad = matvec(H, x) + g
    v = matvec(C, x) - u
    active = v >= -1.e-8
    y = np.zeros_like(u)
    y[active] = np.linalg.lstsq(C[active].T, -grad, rcond=None)[0]
    checks = dict(primal=max(0.,float(v.max())), dual=max(0.,float(-y.min())),
                  stationarity=inf(grad + matvec(C.T, y)), complementarity=inf(y*v))
    require(max(checks.values()) <= 1.e-9, f"Independent KKT check failed at N={N}")
    objective = float(np.einsum("i,i->", x, .5*matvec(H, x)+g))
    require(abs(objective-ref["optimum"]) < 1.e-8, "Reference objective mismatch")
    return dict(horizon=N, optimum=objective, active=int(active.sum()), residuals=checks)


def table_entry(row, ref):
    t = row["first"]
    cells = [t["dz_scaled_inf"], t["dz_inf"], 1.e3*t["lower_bound_2"],
             1.e3*t["upper_bound"], 1.e-21*t["lower_bound_1"], 1.e5*t["r_over_dz"]]
    values = [str(row["N"]), *(f"{v:.4f}" for v in cells), f'{ref["optimum"]:.6f}']
    return ",".join(values)


def check_scalars(record):
    rows = record["cases"]
    require(len(rows) == 8, "Incomplete scalar controls")
    require(all(r["clean"]["status"] == r["wheel"]["status"] for r in rows),
            "Scalar Python status mismatch")
    paired = [r for r in rows if r["profile"]["rows"] == 2]
    reductions = [r["clean"] for r in rows if r["profile"]["rows"] == 1]
    require(all(r["matches_prediction"] for r in paired), "Scalar prediction mismatch")
    require(all(r["clean"]["status"] == "primal_infeasible" and r["clean"]["iterations"] == 1
                for r in paired if r["profile"]["eps"] == "default"), "Scalar false status")
    sign = [r["signed"] for r in paired if r["profile"]["eps"] == "default"]
    tight = [r["clean"] for r in paired if r["profile"]["eps"] == "1e-6"]
    require(all(r["status"] == "solved" for r in reductions+sign+tight), "Scalar controls failed")
    errors = [r["abs_solution_error"] for r in sign+tight]
    small = max(r["abs_solution_error"] for r in reductions)
    require(small < 6.e-6 and .492 < min(errors) <= max(errors) < .500, "Scalar error range")
    return dict(max_direction_error=max(r["direction_prediction_inf_error"] for r in paired),
                max_error_after_row_removal=small,
                error_range_after_sign_or_threshold_change=[min(errors), max(errors)])


def check_profiles(root, scalar, first, scalar_record):
    meta = check_sources(root, scalar)
    data, differences = verify(root)
    require(data["python_controls"] == 48 and not data["python_status_differences"],
            "Python status discrepancy")
    require(data["tracing_controls_matching"] == 144, "Incomplete passive trace comparison")
    refs = {n: kkt(root, n) for n in data["horizons"]}
    reference = (HERE/"reference_rows.csv").read_text().splitlines()[1:]
    require(len(reference) == len({row["N"] for row in data["baseline"]}), "Incomplete first-step reference")
    for row in data["baseline"]:
        require(row["first"]["negative_dz_count"] == 4, "Unexpected negative entries")
        require(reference.count(table_entry(row, refs[row["N"]])) == 1,
                "First-step reference row mismatch")
    require(first["recording_hash"] == data["recording_hash"] and first["profiles"] == 56,
            "First-step data mismatch")
    require(first["worst_direction_error_inf"] < 1.2e-7, "Newton direction reconstruction failed")
    require(first["worst_relation_error"] < 2.e-7, "Friction identity failed")
    for rec in first["all_profiles"]:
        triples = [(t["stage_zero_based"], t["foot_zero_based"], t["axis"]) for t in rec["triples"]]
        require(triples == [(0, 0, "y"), (0, 1, "y")], "Unexpected initial contact pattern")
    for r in first["baseline"]:
        if r["N"] == 10:
            require([round(v, 3) for v in r["triples"][0]["dz_scaled"]]
                    == [-17.442, -17.442, 20.930], "N10 triplet mismatch")
    rows = [r for r in data["rows"] if not r["control"]]
    controls = [r for r in data["rows"] if r["control"]]
    default = [r for r in rows if r["eps"] == "default"]
    require(len(default) == 56 and all(r["first"]["decision"] and r["iterations"] == 1
                                       for r in default), "Initial threshold response")
    finite = [r["first"] for r in default if r["finite"] and r["scale"] == "original" and r["N"] == 10]
    require(len(finite) == 2 and all(round(t["lower_bound_1"]) == -21209 and
            round(t["signed_support_scaled"]) == 20791 for t in finite), "Finite lower example")
    original = [r for r in rows if r["ruiz"] and r["scale"] == "original" and not r["finite"]]
    late = [r for r in original if r["eps"] == "1e-5"]
    require(len(late) == 8 and all(r["status"] == "primal_infeasible" and
            2 <= r["iterations"] <= 4 and not r["first"]["decision"] for r in late), "Late detection")
    recovered = [r for r in original if r["eps"] in ("1e-6", "1e-9")]
    require(len(recovered) == 16 and all(r["quality"]["screen_pass"] for r in recovered),
            "Original runs did not recover")
    max_error = max(r["quality"]["first_command_error_inf"] for r in recovered)
    require(round(max_error, 3) == .190, "First-command error mismatch")
    tight = [r for r in rows if r["eps"] == "1e-6"]
    failed = [r for r in tight if r["status"] == "primal_infeasible"]
    missed = [r for r in tight if r["status"] == "solved" and not r["quality"]["screen_pass"]]
    require(len(tight) == 56 and len(failed) == 2 and all(
        r["N"] == 40 and r["backend"] == "dense" and r["scale"] == "row_and_rhs"
        and r["iterations"] == 4 for r in failed), "Tight threshold exceptions")
    require(len(missed) == 8 and all(r["N"] in (10, 20) and r["scale"] == "row_and_rhs"
            and r["quality"]["objective_distance"] > 1.e-6 for r in missed), "Quality exceptions")
    stops = [r["trigger"] for r in rows if r["trigger"]]
    require(len(stops) == 66 and all(t["signed_support_scaled"] > 0 for t in stops),
            "Scalar sign did not reverse all false stops")
    require(len(rows) == 128 and all(r["signed_status"] == "solved" for r in rows)
            and sum(r["signed_quality"]["screen_pass"] for r in rows) == 112, "Sign control")
    require(len(controls) == 16 and all(r["status"] == r["signed_status"] == "primal_infeasible"
            for r in controls), "Contradiction control")
    iterations = [r["signed_iterations"] for r in controls]
    negatives = [r["signed_trigger"]["negative_dz_inf"] for r in controls
                 if r["signed_trigger"]["negative_dz_count"]]
    require(min(iterations) == 3 and max(iterations) == 10008 and len(negatives) == 12 and
            max(negatives) < 5.e-14, "Contradiction caveat")
    return dict(version=data["version"], recording_hash=data["recording_hash"], sources=meta,
                reference_checks=list(refs.values()), portable_roundoff=differences,
                default_first_triggers=len(default), delayed_original_triggers=len(late),
                max_first_command_error_recovered=max_error, tight_false_stops=len(failed),
                tight_screen_misses_on_reported_solutions=len(missed),
                support_positive_at_false_stops=len(stops),
                signed_hits_on_contradictions=len(controls),
                signed_contradiction_iteration_range=[min(iterations), max(iterations)],
                signed_contradictions_with_tiny_negatives=len(negatives),
                largest_negative_magnitude=max(negatives), scalar=check_scalars(scalar_record))


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("mpc", type=Path, nargs=2)
    p.add_argument("--scalar", type=Path, nargs=2, required=True)
    p.add_argument("--out", type=Path, help="write checked results in a new directory")
    args = p.parse_args()
    evidence = cross_version(args.mpc, args.scalar)
    require(all(evidence[k] == 0 for k in ("changed_status", "changed_iteration_count",
                                          "changed_first_decision")), "Version contrast changed")
    steps = [directions(root, full=True) for root in args.mpc]
    checks = [check_profiles(root, toy, first, rec)
              for root, toy, first, rec in zip(args.mpc, args.scalar, steps,
                                                 evidence["scalar"], strict=True)]
    for check in checks:
        print(check["version"], "verified", check["recording_hash"])
    if args.out:
        args.out.mkdir(parents=True, exist_ok=False)
        save(args.out/"digest.json", evidence)
        save(args.out/"first_step.json", steps)
        save(args.out/"audit.json", dict(
            platform=platform.machine(), python=platform.python_version(), numpy=np.__version__,
            checks=checks, code_hashes={p.name: digest(p) for p in sorted(HERE.glob("*.py"))},
            reference_rows_sha256=digest(HERE/"reference_rows.csv"),
        ))
        save(args.out/"hashes.json", {p.name: digest(p) for p in sorted(args.out.iterdir())})


if __name__ == "__main__":
    main()
