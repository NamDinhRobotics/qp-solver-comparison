"""Run ProxQP stopping-test diagnostics. There is no performance measurement."""
import argparse
import gzip
from hashlib import sha256
import importlib.metadata as md
import json
from pathlib import Path
import platform
import subprocess
import sys

sys.dont_write_bytecode = True
HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
sys.path.insert(0, str(ROOT))
import numpy as np
import scipy.sparse as sp
import problems
from reference_qp import solve
from cases import HORIZONS, design, prepare_case, bytes_for, witness
from prepare import PIN, digest, locate


def dump(path, value):
    with path.open("x") as f:
        json.dump(value, f, allow_nan=False, indent=2, sort_keys=True)
        f.write("\n")


def execute(build, profile, payload, n, m, mode):
    binary = profile["backend"] + ("-pristine" if mode == "clean" else "-hooked")
    cmd = [str(build / binary), str(n), str(m), str(int(profile["finite"])),
           str(int(profile["ruiz"])), profile["eps"], str(int(mode == "signed"))]
    job = subprocess.run(cmd, input=payload, stdout=subprocess.PIPE, stderr=subprocess.PIPE)
    if job.returncode:
        raise RuntimeError(f"{binary} failed {profile}, code={job.returncode}: "
                           f"{job.stderr.decode(errors='replace')}")
    logs = [json.loads(line) for line in job.stdout.splitlines()]
    if not logs or logs[-1].get("kind") != "result":
        raise ValueError("Missing result from native probe")
    return {"result": logs[-1], "tests": logs[:-1],
            "stderr": job.stderr.decode(errors="replace")}


def import_wheel(base, version):
    path = locate(base).parents[1] / "lib" / f"python{sys.version_info.major}.{sys.version_info.minor}" / "site-packages"
    if not (path / "proxsuite").is_dir():
        raise ValueError(f"No matching Python module at {path}")
    sys.path.insert(0, str(path))
    import proxsuite
    if version != proxsuite.__version__ or not Path(proxsuite.__file__).is_relative_to(path):
        raise RuntimeError("ProxSuite Python module and requested headers differ")
    return proxsuite


def wheel_control(module, data, profile, C, u, lower):
    H, g = data["H"], data["g"]
    backend = profile["backend"]
    if backend == "sparse":
        H, C = sp.csc_matrix(H), sp.csc_matrix(C)
        if lower is None:
            lower = np.full(len(u), -np.inf)
    qp = getattr(module.proxqp, backend).QP(len(g), 0, len(u))
    if profile["eps"] != "default":
        qp.settings.eps_primal_inf = float(profile["eps"])
    qp.init(H, g, None, None, C, lower, u)
    qp.solve()
    info = qp.results.info
    return dict(status=str(info.status).split(".")[-1].lower().removeprefix("proxqp_"),
                iterations=int(info.iter), eps_primal_inf=float(qp.settings.eps_primal_inf),
                x=qp.results.x.tolist(), z=qp.results.z.tolist())


def record(build, dest, horizons, wheel):
    if sys.byteorder != "little":
        raise RuntimeError("This raw input format uses little-endian binary64")
    meta = json.loads((build / "build.json").read_text())
    if PIN[meta["version"]] != meta["headers_sha256"]:
        raise ValueError("Unknown build")
    for root, entries in ((build, meta["binaries"]), (HERE, meta["build_inputs"])):
        for name, expected in entries.items():
            if digest(root / name) != expected:
                raise ValueError(f"Changed build input or binary: {name}")
    pw = import_wheel(wheel, meta["version"]) if wheel else None
    dest.mkdir(parents=True, exist_ok=False)
    environment = {
        "python": platform.python_version(), "platform": platform.platform(),
        "versions": {x: md.version(x) for x in ("numpy", "scipy", "clarabel")},
        "python_control": pw.__version__ if pw else None,
        "python_extension": Path(pw._submodule.__file__).name if pw else None,
        "sources": {str(p.relative_to(ROOT)): digest(p) for p in
                    (HERE / "run.py", HERE / "cases.py", ROOT / "problems.py",
                     ROOT / "reference_qp.py")},
        "design": "condensed-mpc-first-test-v1", "horizons": horizons, "seed": 0,
        "build": meta,
    }
    dump(dest / "provenance.json", environment)
    for N in horizons:
        raw = problems.srbd_mpc(horizon=N, form="condensed", seed=0)
        data = dict(H=raw["P_dense"], g=raw["q"], C=raw["G_dense"], u=raw["h"])
        ref = solve(raw, raw["q"], with_primal=True)
        np.savez_compressed(dest / f"n{N}.npz", **data, witness=witness(N))
        dump(dest / f"n{N}.ref.json", ref)
        with gzip.open(dest / f"n{N}.jsonl.gz", "xt", encoding="utf-8") as stream:
            for profile in design():
                C, u, lower = prepare_case(data, profile)
                payload = bytes_for(data, C, u, lower)
                item = dict(profile=profile, input_sha256=sha256(payload).hexdigest())
                for mode in ("clean", "trace", "signed"):
                    item[mode] = execute(build, profile, payload, len(data["g"]), len(u), mode)
                # The released wheel is an additional, independent check. Avoid
                # passing a nondefault preconditioner flag via the Python API.
                if pw and profile["ruiz"] and profile["scale"] == "original" and not profile["finite"]:
                    item["wheel"] = wheel_control(pw, data, profile, C, u, lower)
                stream.write(json.dumps(item, allow_nan=False, separators=(",", ":")) + "\n")
        print(f"N={N} complete", flush=True)
    dump(dest / "hashes.json", {p.name: digest(p) for p in sorted(dest.iterdir())})
    from check import analyse
    out = analyse(dest)
    dump(dest / "summary.json", out)
    for row in out["baseline"]:
        print("Baseline", row["N"], row["backend"], row["status"],
              "signed check", row["signed_status"], flush=True)


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("build", type=Path)
    ap.add_argument("--horizons", default="10,20,30,40")
    ap.add_argument("--wheel-root", type=Path,
                    help="also check original cases with the matching Python module")
    ap.add_argument("--out", type=Path, required=True)
    args = ap.parse_args()
    try:
        ns = [int(x) for x in args.horizons.split(",")]
        if not ns or len(set(ns)) != len(ns) or not set(ns) <= set(HORIZONS):
            raise ValueError
    except ValueError:
        ap.error(f"Use a unique subset of {HORIZONS}")
    record(args.build.resolve(), args.out.resolve(), ns, args.wheel_root)


if __name__ == "__main__":
    main()
