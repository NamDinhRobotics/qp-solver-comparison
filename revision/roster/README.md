# Sixteen solvers through one Python entry point

This experiment asks how long a fresh solve takes when the application
supplies either a condensed array QP or an explicit-state sparse QP to
`qpsolvers.solve_problem`. It complements the [native measurements](../native/README.md).
The outer call is common. Internal storage, conversion, model setup,
factorization, stopping criteria and Python binding costs vary by implementation.
Results describe these interfaces on this family of MPC problems.

## Paths and settings

| Input | Scheduled solvers | Paths |
|---|---|---:|
| Both forms | Clarabel, CVXOPT, DAQP, ECOS, HiGHS, OSQP, PIQP, ProxQP, QPALM, quadprog, SCS | 22 |
| Condensed only | qpmad, eiquadprog, qpOASES with MPC preset | 3 |
| Sparse only | HPIPM OCP in balance mode, qpSWIFT CSC | 2 |

The first row uses the installed qpsolvers 4.13.0 wrappers unchanged.
Both input forms are attempted even for wrappers that convert internally or
reject one form. The five other entries are local plugins registered for
the lifetime of one private recording process. They receive the same
`Problem` type through the same dispatcher. An optional packaged dense HPIPM
entry remains untouched and unscheduled. Registry contents are restored on
exit. Form describes **input to the dispatcher**, independent of the
eventual solver backend.

- Every invocation is fresh, with `initvals=None` and `verbose=False`.
  Packaged wrappers receive no solver-specific keywords. The three dense
  plugins use [the C++ bridge](BUILD.md), including all ten MPC option
  changes and a 10,000-step working-set cap for qpOASES.
- HPIPM receives an optimal control problem (OCP) with `warm_start=0`.
  Each call recovers cost, dynamics and force blocks from CSC matrices.
  States are ordered `x1,...,xN` then controls `u0,...,u(N-1)`. The known
  initial state enters the first dynamics right-hand side. Stages have 13
  state coordinates after stage zero and 12 control coordinates with 24
  upper force inequalities before the terminal stage. Lower masks are
  disabled. A separate dense reconstruction checks every block for every
  input before recording. The stage conversion used by the plugin runs
  again **inside** every call.
- qpSWIFT receives fresh 64-bit CSC buffers and double values through
  the [sparse C adapter](../../supplementary/structured_solvers/swift.c).
  Setup, solve, primal extraction and explicit cleanup occur inside the
  plugin. Both sparse plugins reuse the [pinned API adapters](../../supplementary/structured_solvers/adapters.py).

## Build and preflight

Run from the repository root in Bash, using the isolated Python 3.12
[Linux environment](../../REPRODUCIBILITY.md) and a writable absolute
directory `$work` outside the source tree. The build targets x86-64 with
Haswell-compatible AVX2 and FMA. Follow the [native dependency steps](../native/README.md)
for `CPP_ROOT` and `QPSWIFT_SRC`, including the clean qpSWIFT checkout at
`24608b671d0e7ecde4d14ee8530d1656d6940fd1`. This study does not need the
native sweep executable. Use new output directories and retain the build
receipts. A configured build can be reused across the three processes.

```bash
set -eu
export PYTHON="$VIRTUAL_ENV/bin/python"
export CPP_ROOT="$work/native" QPSWIFT_SRC="$work/qpswift-src"
export CMAKE_POLICY_VERSION_MINIMUM=3.5
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1
export BLIS_NUM_THREADS=1 VECLIB_MAXIMUM_THREADS=1 NUMEXPR_NUM_THREADS=1
bash revision/roster/build.sh "$work/roster-build"
export RICO_ROSTER_LIB="$work/roster-build/libroster.so"
bash revision/roster/structured.sh "$work/roster-hpipm"
source "$work/roster-hpipm/activate.sh"
"$PYTHON" -B -m unittest -v revision.roster.test_roster revision.roster.test_bridge
"$PYTHON" -B -m revision.roster --check-only --run 0 --out "$work/roster-preflight"
```

[structured.sh](structured.sh) builds pinned BLASFEO and HPIPM into a
private prefix and places the HPIPM Python interface in a local target.
It can read local Git mirrors under `$ROSTER_MIRRORS/{blasfeo,hpipm}`.
Each process compiles qpSWIFT in a temporary directory before collection.
The preflight attempts all 27 paths once at horizons 10 and 40, with no
outer durations or pacing. Inspect the printed outcomes, exceptions and
vector checks before collection. A completed preflight means the calls
were logged. It does not certify any solve. In particular, the packaged
quadprog wrapper rejects CSC inputs with `ProblemError`.

## Recording

```bash
export RICO_PACED=1
for seed in 0 1 2; do
  "$PYTHON" -B -m revision.guard --cpu 12 "$work/roster-$seed" \
    "$PYTHON" -B -m revision.roster --run "$seed"
done
```

Use the same eligible CPU throughout. The [guard](../guard.py) supplies
`--out`, waits for idle conditions, pins the process, limits library
threads and retains logs for excluded attempts. Each accepted process
corresponds to one input seed. Within that process a local Python random
generator seeded with `74191 + seed` first shuffles the horizon blocks
8 through 24, 30 and 40. Within each block it draws an independent
permutation of all 27 paths for every round. Rounds −2 and −1 are warmups,
then 0 through 4 are measured. All calls are retained. The design schedules
3,591 attempts per process, including 1,026 warmups, hence 7,695 measured
attempts and 3,078 warmups across 57 horizon/seed pairs. Repetitions on a
fixed pair are repeated calls on the same problem.

Canonical inputs come from `problems.srbd_mpc`. Condensed problems have
`12N` variables with dense `P,G` and no equalities. Sparse problems have
`25N` variables with canonical CSC `P,A,G` and `13N` equalities. All vectors
are dense. Each attempt receives a private copy of the frozen case data.
A monotonic `perf_counter_ns` interval starts immediately before creating
a new `Problem` and covers dispatch, checks in the wrappers, conversion,
setup, solve, status and iteration extraction, and a common float64 primal
copy if exposed. On an exception it covers exception handling through
diagnostic extraction. Warnings are captured on every attempt. The
recorder then requests a pause of at least the elapsed interval or 2 ms,
whichever is greater, including after warmups and failed calls.

The outer timer excludes import and compilation, QP generation, private
input copies, the independent stage check, post-call finiteness and
mutation checks, hashing, storage, numerical scoring and pacing. Internal
solver times are ignored. These paced observations do not measure
continuous controller throughput or establish a worst-case latency bound.

## Archive

An accepted directory is named by `accepted.txt` in each guard output.
Keep the guard records alongside the files in its `data/` subdirectory.

- `design.json` identifies the seed, order, paths, inputs, binaries,
  versions, wrapper sources, affinity and BLAS thread counts.
- `arrays.npz` stores the actual input values as dense little-endian
  doubles under `N_form_key`, for keys `P,q,G,h,A,b` where present.
  `design.fingerprint` checks these values independent of storage format.
- `calls.json` contains every attempt in order with round, path, clock
  bounds in ns, duration, requested pause, wrapper `found` flag, available
  status and iteration count, warnings, exception, input mutation check
  and vector key. Missing fields such as native statuses hidden by a
  wrapper remain null. `unsupported` identifies the explicit sparse
  matrix rejection. A fast rejection cannot establish a successful time.
- `vectors.npz` stores the copied primal returns, including exposed
  unsuccessful and nonfinite vectors, keyed by SHA-256 of their contiguous
  little-endian float64 bytes. `finite` requires the expected shape and
  finite coordinates. Repeated identical vectors share one entry.
- `receipt.json` gives SHA-256 digests of those four files. The raw
  archive contains no shared libraries.

The offline [numerical checks](quality.py) reconstruct the full and
condensed reference conditions and compare returned forces in common
objective coordinates. A wrapper success flag alone cannot establish
agreement. Use the retained failure, feasibility, objective and first-force
diagnostics when interpreting any latency comparison.
