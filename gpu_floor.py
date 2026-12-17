"""Measure particular CuPy dispatch, transfer and factorization paths.

These are microbenchmarks, not QP solves. Their measured costs are neither a
universal lower bound nor a proven upper bound on another GPU implementation.
The path includes Python dispatch, synchronization and allocation. A device
resident implementation, pinned memory and batching change the work being timed.
The batched Cholesky comparison reports measured NumPy stack times separately
from the extrapolated serial baseline.
"""

import json
import statistics
import platform
import importlib.metadata as md
import sys
import time

import numpy as np

try:
    import cupy as cp
except Exception as exc:  # pragma: no cover
    print(json.dumps({"status": "cupy_unavailable", "error": str(exc)}))
    sys.exit(0)


def timeit(fn, reps=2000, warmup=200):
    for _ in range(warmup):
        fn()
    cp.cuda.runtime.deviceSynchronize()
    ts = []
    for _ in range(reps):
        t0 = time.perf_counter()
        fn()
        cp.cuda.runtime.deviceSynchronize()
        ts.append((time.perf_counter() - t0) * 1e3)
    ts.sort()
    return dict(median_ms=statistics.median(ts),
                p99_ms=ts[min(len(ts) - 1, int(0.99 * (len(ts) - 1)))],
                min_ms=ts[0], n=len(ts), samples_ms=ts)


def main():
    dev = cp.cuda.Device()
    props = cp.cuda.runtime.getDeviceProperties(dev.id)
    out = {"status": "ok",
           "gpu": props["name"].decode(),
           "cupy": cp.__version__,
           "runtime_version": cp.cuda.runtime.runtimeGetVersion(),
           "driver_version": cp.cuda.runtime.driverGetVersion(),
           "platform": platform.platform(), "python": platform.python_version(),
           "numpy": md.version("numpy"),
           "kind": "gpu_microbenchmark_not_qp_solve",
           "timing_scope": "host wall time including Python dispatch and device synchronization",
           "cpu_batch_baseline": "measured NumPy stack on host and separate serial extrapolation B x scalar median"}

    # --- 1. eight-element scale + sync -----------------------------------
    tiny = cp.ones(8, dtype=cp.float64)
    out["kernel_launch"] = timeit(lambda: tiny * 2.0)

    # --- 2. round trip of the WBC problem data --------------------------
    # n = 30, n_eq = 18, n_in = 48  ->  P, A, G, and the vectors
    nbytes = (30 * 30 + 18 * 30 + 48 * 30 + 30 + 18 + 48) * 8
    host = np.ones(nbytes // 8, dtype=np.float64)

    def roundtrip():
        d = cp.asarray(host)
        _ = cp.asnumpy(d)

    out["roundtrip_wbc_data"] = timeit(roundtrip, reps=1000, warmup=100)
    out["roundtrip_bytes"] = nbytes  # each direction
    out["roundtrip_total_bytes"] = 2*nbytes
    def transfer_answer():
        d = cp.asarray(host)
        _ = cp.asnumpy(d[:30])
    out["input_and_answer"] = timeit(transfer_answer, reps=1000, warmup=100)
    out["input_and_answer_total_bytes"] = nbytes + 30 * 8

    # --- 3. the smallest useful linear algebra inside a QP iteration ----
    A = np.eye(30) * 3.0 + np.random.default_rng(0).normal(0, 0.01, (30, 30))
    A = A @ A.T
    dA = cp.asarray(A)
    out["cholesky_30x30_gpu"] = timeit(lambda: cp.linalg.cholesky(dA),
                                       reps=1000, warmup=100)

    # the same factorization on the CPU, for scale
    ts = []
    for _ in range(2000):
        t0 = time.perf_counter()
        np.linalg.cholesky(A)
        ts.append((time.perf_counter() - t0) * 1e3)
    ts.sort()
    out["cholesky_30x30_cpu"] = dict(median_ms=statistics.median(ts),
                                     min_ms=ts[0], n=len(ts), samples_ms=ts)

    # --- 4. measured batched factorizations -----
    batch = {}
    for B in (1, 8, 64, 512, 4096):
        host_stack = np.repeat(A[None, :, :], B, axis=0)
        stack = cp.asarray(host_stack)
        np.testing.assert_allclose(cp.asnumpy(cp.linalg.cholesky(stack)),
                                   np.linalg.cholesky(host_stack), atol=1e-12, rtol=1e-12)
        cpu_batch = []
        for i in range(53):
            t0 = time.perf_counter()
            np.linalg.cholesky(host_stack)
            elapsed = (time.perf_counter()-t0)*1e3
            if i >= 3:
                cpu_batch.append(elapsed)
        r = timeit(lambda: cp.linalg.cholesky(stack), reps=200, warmup=50)
        cpu_each = out["cholesky_30x30_cpu"]["median_ms"]
        batch[str(B)] = dict(total_ms=r["median_ms"], gpu_samples_ms=r["samples_ms"],
                             measured_cpu_ms=statistics.median(cpu_batch), cpu_samples_ms=cpu_batch,
                             measured_speedup=statistics.median(cpu_batch)/r["median_ms"],
                             per_problem_ms=r["median_ms"] / B,
                             cpu_serial_ms=cpu_each * B,
                             speedup_vs_cpu_serial=(cpu_each * B) / r["median_ms"])
        del stack
        cp.get_default_memory_pool().free_all_blocks()
    out["batched_cholesky"] = batch

    print(json.dumps(out, indent=2, allow_nan=False))


if __name__ == "__main__":
    main()
