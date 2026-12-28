"""Build a pristine control and traced binaries in a new, private directory."""
from __future__ import annotations
import argparse
from hashlib import sha256
import json
import os
from pathlib import Path
import shutil
import subprocess

HERE = Path(__file__).resolve().parent
# SHA-256 of a sorted sha256sum-style manifest over cmeel.prefix/include/proxsuite.
PIN = {
    "0.8.2": "d280af3345e49e8abd309bdda56bdbcb20cf6bb2176d511ebb6009a67150c31f",
    "0.8.4": "31a80d5e040f63338908493ce4034a1bcf337b47a1564e53ea23d591d9c318dd",
}


def digest(path):
    return sha256(path.read_bytes()).hexdigest()


def tree_digest(root):
    rows = (f"{digest(p)}  {p.relative_to(root).as_posix()}\n"
            for p in sorted(root.rglob("*")) if p.is_file())
    return sha256("".join(rows).encode()).hexdigest()


def locate(base):
    bases = [base, *base.glob("lib/python*/site-packages")]
    matches = {p.resolve() for b in bases for p in (
        b / "cmeel.prefix/include/proxsuite", b / "include/proxsuite",
        b / "proxsuite", b,
    ) if (p / "proxqp/dense/utils.hpp").is_file()}
    if len(matches) != 1:
        raise SystemExit(f"Expected one ProxSuite header root under {base}, got {matches}")
    return matches.pop()


def replace_once(s, needle, change):
    if s.count(needle) != 1:
        raise ValueError(f"Unrecognized instrumentation site: {needle}")
    return s.replace(needle, change)


def instrument(root, backend):
    folder = root / "proxqp" / backend
    dense = backend == "dense"
    target = folder / "solver.hpp"
    s = target.read_text()
    call = "bool is_primal_infeasible = "
    ids = ("qpresults.info.iter_ext, iter, alpha" if dense else
           "results.info.iter_ext, iter_inner, alpha")
    target.write_text(replace_once(s, call, f"::audit::iteration({ids});\n      " + call))

    target = folder / "utils.hpp"
    s = target.read_text()
    start = s.index("global_primal_residual_infeasibility(")
    end = s.index("\n}", start)
    body = s[start:end]
    begin = "  bool res = infty_norm(dy.to_eigen())"
    bounds = ("qpwork.l_scaled, qpwork.u_scaled" if dense else
              "qp_scaled.l.to_eigen(), qp_scaled.u.to_eigen()")
    body = replace_once(body, begin, f"""  ::audit::incoming(
    dy.to_eigen(), dz.to_eigen(), ATdy.to_eigen(), CTdz.to_eigen(),
    {bounds}, ruiz.delta, ruiz.c);
{begin}""")
    body = replace_once(body, "if (!res) {\n    return res;",
                        "if (!res) {\n    ::audit::zero();\n    return res;")

    # The diagnostic toggle changes only the sign of the signed lower-bound dot.
    # There are no separate box constraints in our drivers.
    minus = ".dot(qpwork.u_scaled) -" if dense else ".dot(qp_scaled.u.to_eigen()) -"
    body = replace_once(body, minus, minus + " (::audit::signed_support ? T(-1) : T(1)) *")
    cond = "  res = lower_bound_2 <= upper_bound && lower_bound_1 <= -upper_bound;"
    body = replace_once(body, cond, cond + """
  ::audit::evaluated(lower_bound_1, lower_bound_2, upper_bound, res,
                     dy.to_eigen(), dz.to_eigen(), ATdy.to_eigen(), CTdz.to_eigen());""")
    target.write_text(s[:start] + body + s[end:])


def build(path, base, eigen):
    original = locate(base)
    checksum = tree_digest(original)
    version = next((k for k, v in PIN.items() if v == checksum), None)
    if version is None:
        raise ValueError(f"Unrecognized header tree {checksum}. See README.md for wheel pins.")
    if not (eigen / "Eigen/Core").is_file():
        raise FileNotFoundError(f"Set EIGEN_DIR or CPP_ROOT. Missing {eigen}/Eigen/Core")
    if path == original or original in path.parents:
        raise ValueError("Do not build inside the supplied headers.")
    path.mkdir(parents=True, exist_ok=False)
    pristine = path / "pristine" / "proxsuite"
    hooked = path / "hooked" / "proxsuite"
    for destination in (pristine, hooked):
        shutil.copytree(original, destination)
        if tree_digest(destination) != checksum:
            raise RuntimeError("Header copy failed integrity check")
    for backend in ("dense", "sparse"):
        instrument(hooked, backend)

    cxx = os.environ.get("CXX", "g++")
    flags = ["-std=c++17", "-DNDEBUG", "-O1", "-fno-fast-math", "-ffp-contract=off",
             "-DEIGEN_DONT_PARALLELIZE"]
    manifest = {
        "version": version,
        "headers_sha256": checksum,
        "instrumented_headers_sha256": tree_digest(hooked),
        "eigen_headers_sha256": tree_digest(eigen / "Eigen"),
        "compiler": subprocess.check_output([cxx, "--version"], text=True).splitlines()[0],
        "flags": flags,
        "build_inputs": {name: digest(HERE / name)
                         for name in ("prepare.py", "probe.cpp", "trace.hpp", "build.sh")},
        "binaries": {},
    }
    for backend in ("dense", "sparse"):
        for mode in ("pristine", "hooked"):
            binary = path / (backend + "-" + mode)
            print("Compiling", binary.name, version, flush=True)
            cmd = [cxx, *flags, "-I", str(path / mode), "-isystem", str(eigen),
                   "-DAUDIT_SPARSE=" + str(int(backend == "sparse")),
                   "-DAUDIT_TRACE=" + str(int(mode == "hooked")),
                   str(HERE / "probe.cpp"), "-o", str(binary)]
            subprocess.run(cmd, check=True)
            manifest["binaries"][binary.name] = digest(binary)
    if tree_digest(original) != checksum:
        raise RuntimeError("Wheel headers changed during build")
    with (path / "build.json").open("x") as out:
        json.dump(manifest, out, indent=2, sort_keys=True)
        out.write("\n")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("new_build_dir", type=Path)
    parser.add_argument("wheel_root", type=Path)
    args = parser.parse_args()
    fallback = Path(os.environ.get("CPP_ROOT", ".")) / "src/eigen"
    eigen = Path(os.environ.get("EIGEN_DIR", fallback))
    build(args.new_build_dir.resolve(), args.wheel_root.resolve(), eigen.resolve())


if __name__ == "__main__":
    main()
