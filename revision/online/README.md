# Measured service times in simulated standing MPC

This study asks how a solver's returned candidate and observed service time influence delivery in one **simulated** feedback task. The current state changes the next QP. No hardware commands are issued. The separate [imposed-schedule study](../closed_loop/README.md) tests delays and losses without using any measured times.

## Reproduction

Run from the repository root with the existing [single-thread Linux environment](../../REPRODUCIBILITY.md). Leave all recording directories in place. Use a fresh root for each campaign.

~~~bash
set -eu
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1
export BLIS_NUM_THREADS=1 NUMEXPR_NUM_THREADS=1 VECLIB_MAXIMUM_THREADS=1
python -B -m unittest revision.online.test_online -v
work=$(mktemp -d)
export RICO_PACED=1
for run in 0 1 2
do
  python -B -m revision.guard --cpu 12 "$work/online-$run" \
    python -B -m revision.online --run "$run"
done
python -B -m revision.online.analyze \
  "$work/online-0" "$work/online-1" "$work/online-2" --out "$work/analysis"
~~~

The CPU argument identifies the target logical processor on the study laptop. Use one supported CPU for all runs, leaving any sibling free. The external Linux guard starts a new pinned process after each quiet period. It retains thermal, load and power exclusions. The analysis accepts guarded roots containing accepted.txt. A partial check with fewer roots requires the optional flag below and is ineligible for a complete campaign.

~~~bash
python -B -m revision.online.analyze --partial "$work/online-0" --out "$work/first-inspection"
~~~

The unit tests use untimed functional doubles. An optional full API check omits the outside service clock and pacing. Both trajectories then ignore the deadline. These files are always ineligible for timing analysis.

~~~bash
python -B -m revision.online --check-only --run 0 --out "$work/functional"
python -B -m revision.online.analyze --functional "$work/functional" --out "$work/checked"
~~~

## Decision at each tick

We use the same initial state, target, fixed contact arms, force constraints, Euler plant, 30 ms model step and unknown force pulses as [the standing experiment](../closed_loop/README.md). The only prediction horizon here is $N=40$, corresponding to 1.2 s. The sparse decision vector contains 520 predicted state components followed by 480 ground reaction force components. The 520 equalities and 960 force inequalities use the original physical units. The standing target keeps $q$ fixed. The first block of $b$ is $Fx_t$ and all other blocks are zero. Each path observes its own exact state.

All calls use a fresh qpsolvers Problem and solve_problem with the same sparse CSC representation. PIQP and OSQP use their wrapper defaults. A third arm requests OSQP absolute and relative tolerances of $10^{-9}$ and a 100,000-iteration limit. No initial value or previous workspace is supplied. Each run begins with one separately recorded, unscored priming request per arm at the initial state. The three runs cyclically rotate the order PIQP, OSQP, tighter OSQP. Each run keeps its assigned order at each tick among the remaining arms.

The outer monotonic interval starts before copying the linear term and constructing the state-dependent equality right-hand side. It includes Problem construction, the fresh API call, copying returned vectors, status extraction, primal validation and the first command copy when one is available. Fixed matrix assembly, waiting, numerical reference solutions, trajectory updates, storage and reporting are outside the clock. The monitor uses the wrapper's successful status, a finite primal of the expected shape and

$$
\max\left(
\frac{\lVert Az-b\rVert_\infty}{\max(1,\lVert b\rVert_\infty)},
\frac{\lVert[Gz-h]_+\rVert_\infty}{\max(1,\lVert h\rVert_\infty)}
\right)\le10^{-7}.
$$

Here $z$ is the full primal vector. The wrapper reports success for PIQP_SOLVED and OSQP's solved status. A solved-inaccurate result cannot pass. Multipliers, optimality, objective distance and force error play no role in delivery. The inequality test permits a raw violation up to $2.5\times10^{-5}$ N because the largest bound is 250 N. Every call records native status information when available, including exceptions and rejected results.

- **deadline** accepts a passing command when its recorded interval is at most 30,000,000 ns. Any other outcome holds the last accepted first force block.
- **no_deadline** accepts every passing command, including late commands, in the same simulated tick. This comparison assumes unlimited time for the current update. Invalid candidates still trigger a hold.

The initial fallback shares weight equally among the feet. A held input keeps its original source tick. Neither policy applies a missed result at a future tick. The simulation stops a trajectory immediately after the first post-transition absolute angle component exceeds 0.10 rad. The marker restricts extrapolation of the linear model and has no physical fall interpretation.

## Pairing and physical requests

A single timed request serves both policies of the same solver setting until and including the first valid late candidate. All inputs and outputs before that split are common by construction. A valid late candidate creates different delivery decisions even if its force equals the held force. The first decision difference, first exact force difference, and first difference above $10^{-9}$ N are retained separately. Indices for these events start at zero.

After the split, each surviving policy receives a separate fresh call. Deadline comes first when the tick index plus run index is even. The two calls reverse order otherwise. A split is permanent. States, adaptation and solver outputs can differ subsequently. In particular, OSQP's default adaptive penalty schedule may depend on setup time. Post-split trajectory differences therefore include both state feedback and fresh solver variation. The two policies share the external pushes, schedule and initial condition. The design isolates the first delivery decision exactly and does not attribute all later differences to timing alone.

The service clock runs to completion, even on a miss. Every call is followed by a requested rest of the larger of 2 ms and its measured duration, outside the interval. The model advances by one 30 ms transition regardless of actual wall time. This experiment covers service-time screening of individual commands. It omits physical scheduling, overlapped jobs, preemption, stale queues, estimator latency, actuator dynamics, communication and recovery overhead. Execution times depend on CPU load and the release spacing. They cannot establish a sustained real-time rate, hardware feasibility or stability guarantee.

## Offline audit

The verifier checks the Linux guard, source and input hashes, rotations, request order, monotonic intervals, pacing, original unscaled primal residuals, the online decision, same-request pairing, holds and every state transition. Force and moment balance independently reconstruct the discrete model from [the physical plant](../closed_loop/audit.py). A separate sparse matrix construction must match the saved matrices.

For each distinct state, the verifier forms the condensed force QP outside all service clocks. A Cholesky factorization solves the free problem. If a force inequality is violated by more than $10^{-10}$ N, an independent quadprog solve handles the constrained problem. A backward costate recursion supplies equality multipliers. The lifted sparse solution must meet $10^{-8}$ absolute tolerances on equality, inequality, stationarity, negative inequality multipliers and complementarity. Only byte-identical states share an offline reference.

Finite candidates are evaluated with the same condensed objective $f$ on their returned controls. The offline screen requires the online numerical test and $|f-f^\star|/\max(1,|f^\star|)\le10^{-6}$. The verifier also reports the relative discrepancy after restoring the tracking constant, state lifting error and first-command and horizon errors in newtons. The applied force is compared with the current state's optimal first command even when it came from a hold. A passing offline screen does not certify a robot-specific control tolerance. The offline analysis cannot alter the recorded trajectory.

## Reading the files

Each accepted data folder contains design.json, calls.json, paths.json, vectors.npz and receipt.json. The arrays include the sparse matrices, right-hand sides, visited states and available primal and dual vectors. Numeric prefixes identify calls within a run. Prime requests have tick −1. Each call has a start and end in monotonic nanoseconds. The design includes wall-clock bounds in Unix nanoseconds.

The analysis writes the following separate artifacts in a new directory.

- **summary.json** contains unique request counts and status histograms, guarded run metadata, policy exposure totals, paired decisions, reference checks and comparable RMS summaries.
- **calls.csv** contains one record per physical request including unscored priming. A shared request contributes only once to the measured request count.
- **exposures.csv** contains one row per path and tick. Shared calls contribute two policy exposures. Late and invalid counts overlap. A deadline hold equals an invalid call or a valid late call. The comparison policy holds only invalid candidates.
- **episodes.csv** contains one row per run, solver setting and policy. Observed columns include a marker crossing if present. Exit transitions are one-based. The common columns exclude the first crossing, restricting every trajectory to the same number of post-transition samples. RMS uses the Euclidean norms of the three-dimensional position and attitude errors. Full-horizon summaries use only completed runs. Medians and ranges describe variation across runs.
- **paired.csv** records matched divergence events and differences in RMS over the pre-marker prefix common to that specific pair. This can be longer than the global comparison prefix.
- **references.npz** stores the independent states, force plans, multipliers, costs and residuals. The reference field in the CSV files indexes those arrays.
- **receipt.json** lists SHA-256 hashes of all other analysis files.

The maximum observed request time and the empirical 99th percentile (order statistic of rank $\lceil0.99n\rceil$) describe these short traces. Request counts depend on previous delivery and truncation. For a timing distribution use the unique physical requests. For control comparisons use the common pre-marker window and report all exits. The three run orders provide replication on a single host with the same deterministic pushes. No independence or generalization to other feedback tasks is assumed.
