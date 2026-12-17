"""Matched Python and C++ timings. See README.md for measured boundaries."""
import argparse
import ctypes as ct
import hashlib
from importlib.metadata import version
import json
import os
from pathlib import Path
import platform
import random
import subprocess
import sys
import tempfile
import time
import warnings

import numpy as np
import scipy.sparse as sp
import osqp
import osqp.ext_builtin as ext
import qpsolvers

import problems
import reference_qp
from . import OPTIONS, CASES, PATHS, REPEATS, WARMUPS

HERE = Path(__file__).resolve().parent
INT = np.ctypeslib.ndpointer(np.int32, ndim=1, flags="C_CONTIGUOUS")
DBL = np.ctypeslib.ndpointer(np.float64, ndim=1, flags="C_CONTIGUOUS")


def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def bridge(tmp):
    if sys.platform != "linux" or ext.OSQP_USE_FLOAT or ext.OSQP_USE_LONG:
        raise RuntimeError("Requires Linux OSQP builtin, double precision with int32 indices")
    if osqp.OSQP().ext is not ext:
        raise RuntimeError("Set OSQP_ALGEBRA_BACKEND=builtin")
    lib = Path(ext.__file__).resolve()
    inc = lib.parent / "codegen/codegen_src/inc/public"
    # The standard double/int32 ABI requires neither OSQP_USE_FLOAT nor OSQP_USE_LONG.
    (tmp / "osqp_configure.h").write_text("#pragma once\n")
    cc = os.environ.get("CXX", "c++")
    flags = ["-std=c++17", "-shared", "-fPIC", "-O3", "-Wall", "-Wextra", "-Wl,-z,defs"]
    output = tmp / "bridge.so"
    subprocess.run([cc, *flags, "-I", str(inc), "-I", str(tmp), str(HERE / "bridge.cpp"),
                    str(lib), "-ldl", "-o", str(output)], check=True)
    b = ct.CDLL(str(output))
    b.loaded_library.restype = b.core_version.restype = ct.c_char_p
    if not os.path.samefile(b.loaded_library().decode(), lib):
        raise RuntimeError("Native driver resolved a different OSQP shared object")
    b.invoke.argtypes = [ct.c_int, ct.c_int, ct.POINTER(ct.c_void_p), ct.c_int, ct.c_int,
                         INT, INT, DBL, INT, INT, DBL, DBL, DBL, DBL, DBL, DBL, INT,
                         ct.POINTER(ct.c_double)]
    b.discard.argtypes = [ct.c_void_p]
    meta = dict(shared_object=lib.name, sha256=digest(lib), shared_object_verified=True,
                c_version=b.core_version().decode(), compiler=subprocess.check_output(
                    [cc, "--version"], text=True).splitlines()[0], flags=flags,
                headers={h.name: digest(h) for h in sorted(inc.glob("*.h"))},
                sources={p.name: digest(p) for p in sorted(HERE.glob("*"))
                         if p.suffix in (".cpp", ".py")})
    return b, meta


def fingerprint(arrays):
    h = hashlib.sha256()
    for a in arrays:
        h.update(str((a.dtype.str, a.shape)).encode())
        h.update(a.tobytes())
    return h.hexdigest()


def solve_case(d, b, cycles, warmups, rng, timed):
    G, h, A, rhs, q = (d[k] for k in ("G", "h", "A", "b", "q"))
    n = len(q)
    P = sp.triu(d["P"], format="csc")
    M = G if A is None else sp.vstack([G, A], format="csc")
    P.sort_indices()
    M.sort_indices()
    m = M.shape[0]
    lo = np.full(len(h), -float(ext.OSQP_INFTY))
    l = lo if A is None else np.r_[lo, rhs]
    u = h if A is None else np.r_[h, rhs]
    csc = qpsolvers.Problem(P, q, G, h, A, rhs)
    dense = qpsolvers.Problem(d["P_dense"], q, d["G_dense"], h, d.get("A_dense"), rhs)
    reference = reference_qp.solve(d, q)
    inputs = (P.indptr, P.indices, P.data, M.indptr, M.indices, M.data, q, l, u)
    source_hash = fingerprint(inputs)
    workspace = ct.c_void_p()
    py_workspace = osqp.OSQP(algebra='builtin')
    py_workspace.setup(P, q, M, l, u, **OPTIONS)

    def cpp(mode):
        x, y = np.empty(n), np.empty(m)
        info = np.zeros(3, np.int32)
        ms = ct.c_double()
        rc = b.invoke(int(timed and mode != 1), mode, ct.byref(workspace), n, m,
                      *inputs, x, y, info, ct.byref(ms))
        if rc:
            raise RuntimeError(f"OSQP C interface error {rc}")
        return ms.value, *map(int, info), x, y

    def native_python(persistent):
        if persistent:
            solver = py_workspace
            solver.update(q=q)
        else:
            solver = osqp.OSQP(algebra="builtin")
            solver.setup(P, q, M, l, u, **OPTIONS)
        result = solver.solve(raise_error=False)
        i = result.info
        return i.status_val, i.iter, i.status_polish, result.x, result.y

    def generic(prob):
        r = qpsolvers.solve_problem(prob, solver="osqp", raise_error=False, **OPTIONS)
        i = r.extras["info"]
        return i.status_val, i.iter, i.status_polish, r.x, np.r_[r.z, r.y]

    def attempt(name):
        if name.startswith("cpp"):
            return cpp(2 if name.endswith("persistent") else 0)
        clock = time.perf_counter_ns
        start = clock() if timed else 0
        if name.startswith("python"):
            result = native_python(name.endswith("persistent"))
        else:
            result = generic(csc if name.endswith("csc") else dense)
        return ((clock()-start)*1e-6 if timed else 0), *result

    def assess(name, result):
        ms, status, iters, polished, x, y = result
        r = dict(path=name, ms=ms if timed else None, status=int(status),
                 iterations=int(iters), polish=int(polished))
        if status != 1 or not (np.isfinite(x).all() and np.isfinite(y).all()):
            return dict(r, ok=False)
        value = float(.5*x@(d["P"]@x)+q@x)
        cost = abs(value-reference["optimum"]) / max(1., abs(reference["optimum"]))
        def norm(a):
            return float(np.max(np.abs(a), initial=0.))
        ineq = max(0., float(np.max(G@x-h)))/max(1., norm(h))
        eq = norm(A@x-rhs)/max(1., norm(rhs)) if A is not None else 0.
        stat = norm(d["P"]@x+q+M.T@y)
        r.update(objective=value, objective_error=cost, rel_eq=eq, rel_ineq=ineq,
                 stationarity_inf=stat, vector_sha256=fingerprint([x, y]),
                 ok=bool(cost <= 1e-6 and max(ineq, eq) <= 1e-7))
        return r

    rounds = []
    cpp(1)
    try:
        for k in range(-warmups, cycles):
            order = list(PATHS)
            rng.shuffle(order)
            calls, errors = {}, {}
            for name in order:
                try:
                    calls[name] = attempt(name)
                except Exception as exc:
                    errors[name] = f"{type(exc).__name__}: {exc}"
            rows = []
            for name in order:
                if name in errors:
                    rows.append(dict(path=name, ms=None, ok=False, error=errors[name]))
                    continue
                v = calls[name]
                r = assess(name, v)
                base = calls.get("cpp_persistent" if name.endswith("persistent") else "cpp_fresh")
                if base is not None and r["ok"] and base[1] == 1:
                    delta = float(max(np.max(np.abs(a-c))/max(1., np.max(np.abs(c)))
                                      for a, c in zip(v[-2:], base[-2:])))
                    r.update(vector_error=delta, paired=bool(delta <= 1e-9 and v[1:4] == base[1:4]))
                else:
                    r["paired"] = False
                rows.append(r)
            if fingerprint(inputs) != source_hash:
                raise RuntimeError("An input changed during a round")
            rounds.append(dict(index=k, rows=rows))
    finally:
        if b.discard(workspace):
            raise RuntimeError("OSQP cleanup failed")
    return dict(case=d["meta"]["name"], n=n, m=m, csc_sha256=source_hash,
                reference=reference, rounds=rounds)


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--out", required=True, type=Path)
    ap.add_argument("--run", type=int, choices=range(3), required=True)
    ap.add_argument("--smoke", action="store_true")
    ap.add_argument("--check", action="store_true", help="numerical checks without timing")
    a = ap.parse_args()
    a.out.mkdir(parents=True, exist_ok=False)
    rng = random.Random(37851+a.run)
    cases = list(CASES)
    rng.shuffle(cases)
    cycles, warmup = (2, 1) if a.smoke or a.check else (REPEATS, WARMUPS)
    versions = {p: version(p) for p in ("numpy", "scipy", "clarabel", "qpsolvers", "osqp")}
    with tempfile.TemporaryDirectory() as tmp:
        b, meta = bridge(Path(tmp))
        result = dict(schema=1, run=a.run, smoke=a.smoke, timed=not a.check,
                      cycles=cycles, warmups=warmup, settings=OPTIONS, binary=meta,
                      python=platform.python_version(), versions=versions,
                      cpu=sorted(os.sched_getaffinity(0)), cases=[])
        with warnings.catch_warnings():
            warnings.filterwarnings("ignore", message="Converted matrix .*")
            for name in cases:
                d = (problems.wbc_id(seed=0) if name == "wbc_id" else
                     problems.srbd_mpc(int(name.split("_N")[1]), form="condensed", seed=0))
                rec = solve_case(d, b, cycles, warmup, rng, not a.check)
                result["cases"].append(rec)
                ok = sum(r["ok"] and r.get("paired", False)
                         for rnd in rec["rounds"] for r in rnd["rows"])
                print(name, "paired successes", ok, "/", (cycles+warmup)*len(PATHS), flush=True)
        with (a.out/"interface.json").open("x") as stream:
            json.dump(result, stream, allow_nan=False, separators=(",", ":"))
            stream.write("\n")


if __name__ == "__main__":
    main()
