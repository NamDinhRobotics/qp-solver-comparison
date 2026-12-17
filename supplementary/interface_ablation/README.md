# Same-library interface comparison

This supplement asks how elapsed time changes when a caller reaches the **same OSQP binary** through C++ or Python. It covers the synthetic WBC problem and seed 0 of the condensed MPC family at horizons 10, 20, 30 and 40. The historical comparison of quadprog with eiquadprog also changed the solver implementation. These measurements cannot identify the cause of that historical gap.

## Setup and execution

Use the repository's prospective Python environment on Linux with a C++17 compiler. Tested with OSQP 1.1.3, builtin algebra, int32 indices, double precision and qpsolvers 4.13.0. Run from the repository root. The OSQP wheel must provide public headers and export the C API from its builtin extension. The bridge compiles in a temporary directory, links to the extension already loaded in the Python process and checks the resolved library with `dladdr`. Each run records its SHA-256, header and driver hashes, package versions, C library version, compiler flags and process CPU affinity.

For functional checks, use a new directory each time.

```bash
python -m unittest supplementary.interface_ablation.test_analysis
python -m supplementary.interface_ablation --check --run 0 --out check-interface
```

The top-level study launcher controls timing conditions. The individual entry points below show how to collect three complete runs on an otherwise idle host under the same affinity and numerical thread settings. A smoke run, an untimed check or incomplete rounds are ineligible for the analysis.

```bash
python -m supplementary.interface_ablation --run 0 --out interface-0
python -m supplementary.interface_ablation --run 1 --out interface-1
python -m supplementary.interface_ablation --run 2 --out interface-2
python -m supplementary.interface_ablation.analyze interface-0 interface-1 interface-2
```

## Measurements

Pair the six paths within each round and shuffle the order of cases and calls with seed 37851 plus the run identifier. Each run starts a new process. Three unscored rounds precede 20 scored rounds per case, giving 60 timed observations per path and case across all three runs. Static problems repeat unchanged. This design controls for solver work on one input and does not estimate variation across robots or random problem draws.

All paths use the builtin solver, `eps_abs = eps_rel = 1e-6`, 100,000 iterations maximum, termination checks every 25 iterations, adaptive rho at a fixed interval of 50 and polishing enabled. Warm starting is disabled. The equality rows follow the inequality rows. The driver prepares the upper triangle of P, the stacked constraint matrix and bounds in OSQP storage before the native and direct Python calls. The qpsolvers paths start from an existing Problem with separate equality and inequality data and include assembly inside the call.

| Path | Timed scope |
| --- | --- |
| cpp_fresh | Construct matrix views and settings, setup, solve, copy x and y into caller-owned storage and clean up. |
| python_fresh | Construct OSQP object, setup, solve and retrieve Python results including status and x and y. Includes Python conversions and wrapper object management. |
| qpsolvers_csc | Call solve_problem using already sparse matrices and upper-triangular P. Includes constraint stacking, setup, solve and unpacking including concatenation of duals. |
| qpsolvers_dense | Same generic call with full symmetric dense P and dense constraint matrices. Includes conversion to sparse format. |
| cpp_persistent | Native update of the unchanged linear term, solve and copy outputs. |
| python_persistent | Python update of the unchanged linear term, solve and retrieve results. |

For the persistent paths the solver is set up once before the rounds. Its internal state can still include an adapted penalty parameter even though iterates are reset. Compare fresh with fresh and persistent with persistent. The Python paths use `perf_counter_ns` and C++ uses `steady_clock`. Native timing starts inside C++ after crossing the driver boundary. It excludes allocation of the caller's result buffers. The Python timings include wrapper-specific allocation and processing. Treat the contrasts as differences in end-to-end interface costs under these conventions. They do not isolate interpreter instructions or predict another solver's overhead.

## Validation and statistics

The driver computes an independent numerical optimum via Clarabel and dense KKT refinement before timing. For every attempt it records status, iterations, polishing outcome, elapsed time, numerical checks, result-vector hashes and deviations from the corresponding native path. A comparison requires successful calls, relative objective distance at most 10⁻⁶, normalized equality and inequality errors at most 10⁻⁷, matching iteration and polishing outcomes, and relative infinity-norm discrepancies at most 10⁻⁹ for both primal and dual vectors. Relative errors use denominators floored at one. Stationarity is reported separately. A failed quality check or pairing in any round, including warmup, suppresses that path's timing summary. Raw attempts remain available in `interface.json`.

Ratios use Python or a generic wrapper in the numerator and the indicated baseline in the denominator. For example, above one for python_fresh_over_cpp_fresh means that Python took longer. The effect estimate is the median of paired ratios or differences, alongside the three individual run medians. The 95% percentile interval comes from 5,000 bootstrap draws, resampling three runs with replacement and 20 paired rounds within each sampled run. All contrasts within a case use the same draws. Only three independent runs are available and serial dependence may remain. The intervals are descriptive for this host and input.
