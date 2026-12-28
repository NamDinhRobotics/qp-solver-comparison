# Dynamic MPC replay

This experiment compares cold calls, persistent resets and retained iterates across four horizons and three contact or load conditions. All paths for a given seed see the same inputs, including on steps where the previous solve failed. This is a numerical replay with one shared state rollout per case. It provides no direct evidence about robot tracking, stability or real-time guarantees.

## Reproduce

Use the repository root and the separate Linux environment described in [REPRODUCIBILITY.md](../../REPRODUCIBILITY.md). The modules use NumPy, SciPy, DAQP, quadprog, ProxSuite, OSQP, qpsolvers and threadpoolctl from [the Linux package list](../../supplementary/requirements-linux.txt). No URDF or GPU is needed for this study. The external guard requires the CPU topology and Linux sensors described in the main instructions. Select a physical performance core and keep its SMT sibling free.

Check the submitted ratios and the functional tests first. The functional replay bypasses the collection timer. Its output is ineligible for publication as timing evidence.

```bash
python -B -m revision.dynamic.historical
python -B -m unittest revision.dynamic.test_dynamic -v
python -B -m revision.dynamic --run 0 --scenario trot --horizon 10 \
  --smoke --check-only --out /path/to/new-check
python -B -m revision.dynamic.analyze /path/to/new-check \
  --partial --out /path/to/new-check-audit
```

For the complete article recording layout on logical CPU 12, use [the revision collector](../README.md). The following standalone example uses one new directory per horizon and run. The example groups the three scenarios for a given horizon and run inside a single guarded recording block. The guard pins the child, waits for quiet, checks for interruptions, excludes contaminated trials and appends `--out` to the recording command. A software error stops the batch. Preserve all earlier output directories when retrying.

```bash
set -eu
export RICO_PACED=1 QPBENCH_CPUS=12
dest=$(mktemp -d)
jobs=()
for run in 0 1 2; do
  for n in 10 20 30 40; do
    root="$dest/dynamic-$n-$run"
    python -B -m revision.guard --cpu 12 "$root" python -B -m revision.batch \
        dynamic --run "$run" --horizons "$n"
    accepted=$(cat "$root/accepted.txt")
    for kind in baseline stress trot; do
      jobs+=("$root/$accepted/data/$kind-$n-$run")
    done
  done
done
export OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 OMP_NUM_THREADS=1
taskset -c 12 python -B -m revision.dynamic.analyze "${jobs[@]}" --out "$dest/summary"
python -B -m revision.dynamic.tables "$dest/summary/summary.json" --out "$dest/tables"
```

A single recording may also be collected with `python -m revision.guard --cpu 12 NEW_FOLDER python -B -m revision.dynamic --horizon 10 --scenario stress --run 0`. The accepted job is then at `NEW_FOLDER/<accepted attempt>/data`. Six-step contact phases and 60-step input sequences are fixed. The optional nine-step `--smoke` mode covers a switch and is always excluded from the full tables.

Set `RICO_PACED=1` for a thermally paced recording. After every solver call, including the priming call, the collector requests a rest equal to the preceding measured duration or 0.5 ms, whichever is larger. It also applies that rule after each reference-generation step. The rest is outside the solver time interval, and the CPU-temperature guard remains active throughout. Elapsed times describe this spaced-call protocol and may differ from continuous operation through cache and clock changes. In particular they cannot establish sustained throughput. The default value `0` disables pacing. The manifest records the effective policy and the analyzer rejects mixed collections. Check-only mode never invokes either clock or rest function.

## Inputs and scope

Each scenario uses the linear single-rigid-body model in [problems.py](../../problems.py), a 12 kg body, four 3D force slots, 13 states, 30 ms sampling, and the original quadratic weights. The SRBD matrices stay fixed. This study covers solve and vector-update costs after both QP representations have been assembled. It does not measure relinearization or condensing. For each horizon 10, 20, 30 and 40 there are three trajectories numbered 0, 1 and 2. A run index is also a trajectory seed. Replaying one trajectory is not a set of independent experiments.

1. **Baseline.** Four contacts. The historical sequence uses the DAQP driver at `sigma=1e-4` from [warmstart_controlled.py](../../warmstart_controlled.py). The same disturbance scale is applied separately to orientation (rad) and velocity (m/s). It tracks a forward speed of 0.4 m/s and height of 0.30 m. The friction coefficient is 0.6 and the normal-force interval is 5–250 N. At horizon 10 and seed 0 this reproduces the input sequence used in the central row comparison of the original study. This case tests small changes in the linear term. It does not represent a deliberately active load limit.
2. **Force limits.** Four contacts, friction coefficient 0.35 and 5–45 N normal bounds. The desired horizontal velocity cycles through (1.3, 0.65), (−1.3, 0.65), (1.3, −0.65), (−1.3, −0.65) m/s, changing every six steps. Lateral and forward position targets extrapolate that command from the current state. The vertical velocity target alternates ±0.45 m/s and the height target alternates 0.335 and 0.265 m. Angular velocity targets are zero. The command is held across each prediction horizon. Demanding targets produce binding friction and normal-force rows while feasibility remains guaranteed by the existence of admissible forces and the absence of state constraints.
3. **Trot schedule.** The support pair alternates front-left plus rear-right and front-right plus rear-left every six samples (0.18 s). The prediction horizon includes all upcoming switches at stage-specific offsets. Stance friction is 0.6 and the interval is 5–100 N. Swing bounds enforce zero vertical force. Together with the four friction faces this implies zero tangential forces. This creates redundant tight rows at swing feet. They are excluded from counts of active stance inequalities. A second implementation independently eliminates swing forces for the numerical reference. The task tracks the baseline translational reference and zero angular velocity. There is no impact model, limb dynamics or measurement from a physical gait. This case isolates changes in support and is deliberately distinct from the force-limit case.

The last two scenarios propagate the first command of an unmeasured reduced quadprog solution. They use the same disturbance model as the baseline. The state trajectory is replayed even after a solver error. A force of mg divided by the support count, applied vertically to each stance foot with zero force at swing, is a feasible force witness at every step. The linear dynamics define the corresponding future states.

## Calls and state transfer

Every sample has 12 force variables per stage, including swing slots. The sparse formulation also has 13 states per stage. The rows and variables keep fixed meanings indexed by prediction stage and physical foot. Warm reuse applies the identity mapping in those coordinates, without a stage shift or foot permutation. A retained point can be infeasible at the next update. Only successful and finite returned points supply the next explicit guess. The restart comparison discards all workspace at a current-support switch, even though future stages may already have changed in earlier updates.

| API | Cold | Reset | Warm or guess |
|---|---|---|---|
| DAQP | Allocate and set up a fresh model. | Reuse the allocation but pass fresh sense flags, zero for inequalities and five for immutable active equalities. | Update vectors while keeping the working set. The sparse formulation is submitted as a dense full-space QP. |
| ProxQP | Create and initialize the corresponding dense or sparse backend. | Use the equality-constrained initial guess after each update. | After the first solve enable `WARM_START_WITH_PREVIOUS_RESULT`. The infeasibility threshold is 10⁻⁹ in every arm, matching the workaround used by the submitted warm experiment. |
| OSQP direct | Allocate, set up and solve with the native Python API. | Keep the object but set `warm_starting=False`. | Enable retained primal and dual iterates. Adaptive penalty and update costs are part of the observed API behavior. |
| OSQP generic | Call `qpsolvers.solve_problem` with no initial value. | Unavailable. | Supply only the previous primal through `initvals`. The adapter constructs and sets up a new OSQP object on each call. |

DAQP uses package defaults. ProxQP uses absolute tolerance 10⁻⁸ and zero relative tolerance, with limits of 100 outer and 300 inner iterations. OSQP uses 10⁻⁸ for both tolerances, 25 iterations between termination checks and adaptive penalty checks, and a 6,000-iteration limit. These settings were chosen for an independent comparison under the same external quality test. They do not reproduce the historical defaults. A status of solved inaccurate is excluded. An unsuccessful call is recorded with its latency and the next persistent step recreates a fresh object. A failed result is never passed to the next step.

For each arm one separate priming call precedes a new workspace. Step zero is its initial solve. The 59 remaining calls correspond to identical chronological indices across arms. Native calls include setup or update and solve from prepared arrays. Generic calls include the wrapper, conversion and setup, with the Python Problem created before timing. Python extraction, copying outputs for the record and checking fidelity occur outside each timed interval. The order of arms is shuffled with the recorded pseudorandom seed. The code uses a single CPU and one BLAS thread. It preserves all failures and checks the input arrays for mutations.

## Quality and interpretation

The reference is quadprog on the reduced condensed problem obtained by removing the three force components of each swing foot. It is independent of the measured solvers. We test primal feasibility, dual sign, complementarity and the stationary gradient on supported coordinates to an absolute threshold of 10⁻⁸. In the full representation the omitted variables are zero by equality and their unrestricted multipliers cancel the remaining gradient components. The archived reference uses ordinary floating-point arithmetic. A stance row is active when its force slack has magnitude at most 10⁻⁶ N. The change count is the symmetric difference of consecutive geometric active sets at the same stage indices. A second count compares shifted stages over the common N−1 steps.

Every successful result is judged on the same condensed force objective and its own constraints. The screen requires absolute objective difference divided by max(1, absolute reference objective) at most 10⁻⁶ and maximum normalized primal violation at most 10⁻⁷. Inequalities use max(1, infinity norm of the right-hand side). The equality block, when present, has its own corresponding normalization. The full tracking cost with its constant restored, first force error, horizon force error, swing force, state consistency and solver dual diagnostics are reported separately. Agreement under this screen does not imply a user-specific force tolerance, stability or a hard time bound.

The 36 full jobs contain 51,840 measured attempts across the 60-step paths, including initialization, plus 864 separately recorded priming calls. Per condition, the ordinary comparison uses 177 paired updates. The current-switch comparison uses 27 updates. For each seed the numerator and denominator use separate median times over exactly the same step indices. The summary takes the median of those three ratios and reports their range. These descriptive ranges do not estimate a sampling confidence interval. The raw elapsed ratio includes every attempt, even failed calls. A qualified ratio requires all three seeds, successful priming, and the external quality screen on every measured solve of both full arms, including step zero. The stricter whole-arm rule also applies to ratios around a switch. Where any check fails the report keeps raw timings, counts and error events without claiming an equal-quality speedup.

## Files and verification

Each job has a manifest with file checksums, source fingerprints, software versions, CPU affinity and run order. The sequence archive contains states, commands, both linear terms, support masks, bounds, reference multipliers, force trajectories and the first command used at each step. Each API path has JSON records with status, iteration count when available, timing, numeric diagnostics and restart markers. The matching compressed array archive preserves x, z and y for every successful solve. NaN rows are missing-vector markers for failed solves. The analyzer verifies job hashes, rebuilds the model, checks dynamics and costs, recomputes all solver diagnostics and checks failure handling and policy assignment. It verifies enclosing eligibility files and idle logs when present. A detached data-only export sets `all_guards_verified` to false and therefore requires its separately retained host logs for independent timing review.

- `coverage.csv` reports activity, changes, switches and maximum reference residuals.
- `paths.csv` and `by_seed.csv` count attempts, gate failures, late calls and numeric extremes.
- `updates.csv` contains the main ratios. `ratios.csv` also covers changing active sets, command jumps and switch windows.
- `events.jsonl` lists unsuccessful or out-of-screen steps, including any priming status failure.
- `summary.json` combines campaign metadata, path results and ratios. `SHA256SUMS` covers the generated outputs.
- `dynamic-replay.tex`, `dynamic-osqp.tex` and `dynamic-counts.tex` are optional tables for a complete campaign and require the LaTeX booktabs package.

The analysis accepts explicit job paths in any order. It rejects duplicate jobs, mixed versions and changed measurement code. Use `--partial` only for functional diagnostics or incomplete collections. The default analysis requires exact model hashes. If numerical libraries on another machine produce a different matrix digest, the optional `--portable` pass still reconstructs the model and checks all vectors and metrics with a slightly wider numerical comparison tolerance. The original quality thresholds do not change.
