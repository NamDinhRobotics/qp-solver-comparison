# Native formulation, preset and latency experiments

Run commands from the repository root. All outputs require fresh directories. The two input archives of the submission, the original JSON files and the published supplementary measurements remain separate. Only the new native executable is used for these experiments.

## Build and test

Use the isolated Python 3.12 environment from [the Linux instructions](../../REPRODUCIBILITY.md), with the NumPy, SciPy and Clarabel versions specified there. Run the shell examples under Bash. Select a writable, private `work` directory outside the source tree. The first step can be omitted if the standard pinned native dependencies have already been built there.

```bash
set -eu
export PYTHON="$VIRTUAL_ENV/bin/python"
export CPP_ROOT="$work/native"
export CMAKE_POLICY_VERSION_MINIMUM=3.5
source reproducibility/native-refs.sh
bash build_deps.sh
```

Prepare two further pinned trees. A clean existing checkout at each requested commit can also be used.

```bash
export PIQP_ROOT="$work/piqp-src"
export QPSWIFT_SRC="$work/qpswift-src"
git clone --no-checkout https://github.com/PREDICT-EPFL/piqp.git "$PIQP_ROOT"
git -C "$PIQP_ROOT" checkout --detach bcb7c4ea4a0e5396f4f347e084fc77761f5319e6
git clone --no-checkout https://github.com/qpSWIFT/qpSWIFT.git "$QPSWIFT_SRC"
git -C "$QPSWIFT_SRC" checkout --detach 24608b671d0e7ecde4d14ee8530d1656d6940fd1
export RICO_NATIVE_BUILD="$work/native-executable"
bash revision/native/build.sh "$RICO_NATIVE_BUILD"
"$PYTHON" -B -m unittest revision.native.test_native -v
```

The build needs a little-endian x86-64 Linux system, a C++17 compiler, a C compiler and the standard native dependencies. The single executable uses PIQP 0.8.1 headers without BLASFEO, direct Eigen dense or sparse matrices, the qpSWIFT C adapter, and the pinned qpmad, eiquadprog and qpOASES sources. The manifest records exact commits, executable and source hashes, compiler versions, flags and numeric values of the ten qpOASES settings. The standard dependency builder records a separate manifest. The default architecture flag is `-march=native`. Rebuild on the target CPU.

## Quiet collection

Use an idle system and select an eligible physical performance core with an idle SMT sibling, using [the revision guard](../guard.py). Its CPU pinning, single-threaded libraries, power and thermal checks apply to each block. Use a new output directory per attempt and keep all logs, including excluded attempts. None of the commands uses privileged operations.

```bash
export QPBENCH_CPUS=4
export RICO_PACED=1
"$PYTHON" -B -m revision.guard "$work/smoke" "$PYTHON" -B -m revision.batch native-smoke
"$PYTHON" -B -m revision.guard "$work/sweep" "$PYTHON" -B -m revision.native --phase sweep
"$PYTHON" -B -m revision.guard "$work/ablate" "$PYTHON" -B -m revision.native --phase ablate
"$PYTHON" -B -m revision.guard "$work/tail-fast" "$PYTHON" -B -m revision.native --phase tail-fast
"$PYTHON" -B -m revision.guard "$work/tail-hot" "$PYTHON" -B -m revision.native --phase tail-hot
```

For shorter uninterrupted windows, run the same phase in distinct guard directories with `--slot` appended to the measurement command. Supply every slot exactly once to the audit in place of the corresponding phase directory. The sweep has slots 0–2 (seeds), the ablation has slots 0–3 (disjoint mask sets), and tail-fast has slots 0–4 (one solver configuration each). The changing-input sequence stays in one block. If another rotation is needed, `--run` changes the order seed. Analyze rotations separately. Smoke results are diagnostic only.

### Release cadence and cooling

The paced profile uses `RICO_PACED=1` or `--pace periodic`. After an excluded run, retain its decision log and restart the affected experiment in a new directory. A complete campaign uses one cadence profile, one binary and one run index. By default it also uses one CPU throughout. The optional CPU assignment described below applies to disjoint experiments. The original continuous profile remains selectable with `RICO_PACED=0`. Do not pool recordings from different profiles.

In the paced sweep and ablation, a new release follows the preceding outer elapsed time plus a rest of at least the greater of 2 ms and that elapsed time. Tail releases are at least 1 ms apart for WBC and 30 ms apart for MPC. No missed release causes a catch-up burst. Every 100 measured MPC tail calls, allow another 750 ms for cooling before the next call. Each 10,000-call MPC tail therefore consists of 100 blocks with 99 cooling breaks. The hot solver state persists across breaks. A separate optional `--pace recovery` profile enforces at least twice the preceding elapsed time between tail releases as well. Intervals are logged as requested spacing, start-to-start interval and elapsed wait in the three columns of `schedule_ns`. Units are nanoseconds. The audit checks the schedule against the observed prior call duration.

Both clocks exclude the wait and the deliberate cooling breaks. Pacing affects cache and frequency behavior, so the resulting task-service distributions apply to this release policy. The measurements do not capture scheduler-to-completion latency or uninterrupted throughput. Paced tail archives use uncompressed NumPy storage to avoid a burst of compression work at the end of the monitored block.

### Separate logical CPUs for disjoint experiments

If repeated thermal exclusions prevent completing all work on one CPU, select a CPU per experiment before continuing. Retain every exclusion and repeat the whole affected comparison on its selected CPU. Never splice together two CPUs within a comparison. The three permitted groups are the formulation sweep, the qpOASES ablation and the latency study. Both `tail-fast` and `tail-hot`, including every WBC and MPC arm, belong to the same latency study. The guard verifies actual placement independently of the requested assignment.

For example, keep the sweep on logical CPU 4 and run the ablation on CPU 12. Each of the four distinct ablation slots covers ten settings at both horizons. The slots can be collected in separate guarded windows. Supply the four accepted slots instead of the unsplit ablation result.

```bash
for s in 0 1 2 3; do
    "$PYTHON" -B -m revision.guard --cpu 12 "$work/ablate12-$s" \
        "$PYTHON" -B -m revision.native --phase ablate --run 0 --slot "$s" --pace periodic || break
done
```

When collecting the two latency phases, pass the same `--cpu` to both guards. To analyze this example with both latency phases on CPU 12, use the following command. If both use CPU 4, change only the declaration to `--cpu-map sweep=4,ablate=12,tails=4` and supply the corresponding recordings.

```bash
"$PYTHON" -B -m revision.native.analyze --complete --cpu-map sweep=4,ablate=12,tails=12 \
    --out "$work/native-analysis" "$work/sweep" "$work"/ablate12-{0,1,2,3} \
    "$work/tail-fast" "$work/tail-hot"
```

All three group assignments are mandatory when using `--cpu-map`. Any nonnegative Linux logical CPU may be specified. An omitted map requires one common CPU. The audit checks each assignment against the measured affinity and guard decision. It records the policy and requested map in `summary.json`, the observed CPU for each case in `cases.json` and CPU labels in the result CSV files. The table exporter independently checks the labels against the guards and prints the relevant CPU in each caption. Each comparison is confined to its group. Absolute times across separate groups do not establish a solver speedup or a CPU effect.

## What each clock measures

All arms enter a single C++ process per input. Python creates inputs, launches the process and retains observations outside all timers. The principal cold clock includes adapter conversion, copying, object construction, setup, solve, retrieval of the primal solution and destruction of the cold solver. A second nested clock records the backend solve function alone. For qpOASES cold this is the library's combined `init` call. The comparable measure across methods is the outer clock. The validation, binary log and compression are outside the clock. No cost from the original paper's Table 10 is subtracted.

| Mode | Starting data | Included in the outer clock |
|---|---|---|
| prepared | canonical sparse or dense matrices | cold call through retrieval |
| cached | fixed model operators | recompute sparse state cost and initial dynamics right-hand side or dense linear term, then cold call |
| rebuild | discrete A, B, weights, force bounds, state and reference | construct sparse matrices or dense Sx, Su, projected Hessian, cost and inequalities, then cold call |
| options | prepared condensed QP | fresh qpOASES call for one mask |
| fixed_tail | prepared WBC or MPC QP | repeated cold call |
| changed_tail | initialized qpOASES object, next linear term | warm call through primal retrieval |

In the two online paths, an assembly clock ends before the solver adapter begins. The primary result comes from directly timing the complete operation. The freshly built input objects are released after this clock. The cached path reuses the fixed matrices, without caching a solver or its factorizations. The state and reference stay fixed within a cell. Each assembly starts with already-discretized dynamics. Neither differentiation of the robot model, sensing nor actuation is timed. A rebuilt matrix is verified before and after each case against both canonical forms. Speed differences concern this reconstruction algorithm. A dedicated real-time condensing implementation can have different costs.

## Design and inference

**Formulation.** For each integer horizon 8–24 and at 30 and 40, use seeds 0, 1 and 2 from `problems.srbd_mpc`. At 10, 14, 20 and 40, also evaluate separate nonzero-yaw linearizations at −0.12, 0.09 and 0.15 radians for those seeds. Each uses one fixed A and B over its horizon. These auxiliary inputs test sensitivity to changed matrices. Their canonical dense form uses a triangular solve of the lifted equations as a cross-check on the C++ impulse-response implementation. They stay outside the nominal curves.

For each of 69 cases the 18 method–mode combinations are randomized within each of two warmup and five measured rounds. The six paths are PIQP sparse, qpSWIFT sparse, PIQP dense, qpOASES MPC dense, qpmad dense and eiquadprog dense. The roster before adding the last two candidates has two sparse and two dense paths. The after comparison changes only the dense candidates. A separate pairing compares PIQP with itself in both forms. This native experiment has its own roster, machine and timer. It cannot retroactively append native calls to an old Python timing table.

Each paired ratio divides the fastest eligible sparse median by the fastest eligible condensed median within a common input and mode. Ratios below one favor the sparse form. The summary reports the median and observed range across seeds, along with the number of eligible pairs. A sign change requires complete paired coverage at adjacent measured horizons. The sparse and condensed force vectors are also compared directly by round. Each 12-element first block contains four three-dimensional commands in newtons.

**Preset changes.** For N = 10 and 40 at nominal seed 0, set the ten double-precision fields that differ between the two qpOASES presets. Mask 0 gives defaults and 1023 gives the MPC preset. Both use silent printing. Change each field individually on both backgrounds. Also pair every other field with `initialStatusBounds` on each background, for 40 distinct masks. The 40 are shuffled and partitioned into four blocks of ten. Within each block one warmup and three measured rounds use a random order. Record the code and final number of working-set recalculations (`nWSR`) for every attempt, with an input budget of 10,000. The reported contrasts hold the other nine requested fields fixed. They probe local interactions with the initialization field. The other interactions remain unexplored.

The role of the initial bounds can be audited at the recorded qpOASES commit. [Variable-bound setters](https://github.com/coin-or/qpOASES/blob/2a576ab7f5761918b66b726f55097855b73ee54b/include/qpOASES/QProblemB.ipp#L312-L377) materialize omitted bounds as ±INFTY. Both presets enable far bounds. This matters to [internal classification](https://github.com/coin-or/qpOASES/blob/2a576ab7f5761918b66b726f55097855b73ee54b/src/QProblemB.cpp#L1324-L1343) and [initialization without supplied iterates](https://github.com/coin-or/qpOASES/blob/2a576ab7f5761918b66b726f55097855b73ee54b/src/QProblemB.cpp#L1585-L1613). The default lower status and the MPC inactive status can therefore start different auxiliary sets even when physical constraints are written as matrix inequalities.

**Deadline diagnostics.** Retain 10,000 sequential calls per arm after three warmups, using the release policy above. The fixed cold workloads are seed-0 WBC with qpmad and eiquadprog, and nominal N = 40 MPC with PIQP sparse, qpSWIFT sparse and eiquadprog condensed. The sixth arm runs one qpOASES MPC hot-start chain on the nominal condensed N = 40 QP. Start at the original q, then use g[i] = q[i] (1 + 0.001 sin(0.1 r + i)), with r = 0,1,2 for warmups and 3–10002 for measurements. Both clock and checks refer to the perturbed problem. Dual recovery takes place after the timed interval. A failed chain is never silently restarted. Return codes, skipped rows, failed quality checks and missed budgets remain visible.

Use the arithmetic median, empirical p99 and p99.9 (ranks 9,900 and 9,990 of 10,000 in ascending order), maximum, count above 1 ms for WBC or 30 ms for MPC, and count over budget or unusable. These are observed solver-path latencies on one machine. No worst-case bound or closed-loop performance guarantee follows. The changing sequence is deterministic and correlated. The static WBC stress tests and contact-switch sequences are separate experiments.

The paced analysis keeps all measured releases in the primary statistics. `cooldown.csv` separates 99 first calls after a cooling break from the remaining 9,901 calls per MPC arm. The two groups can have different input phases, cache states and clock frequencies. This contrast is descriptive. `tail_blocks.csv` provides counts, medians and maxima for each successive group of 100 WBC or MPC calls. The audit reconciles each table's counts against the full arm. Upper empirical quantiles are reported only for groups with at least 1,000 observations.

## Independent audit

```bash
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1
"$PYTHON" -B -m revision.native.analyze --complete --out "$work/native-analysis" \
  "$work/sweep" "$work/ablate" "$work/tail-fast" "$work/tail-hot"
```

Use `--allow-smoke` instead of `--complete` only with smoke inputs such as the four individual phase subdirectories under the accepted smoke attempt's `data/`. A full audit requires 6,210 sweep, 240 ablation, 50,000 fixed-tail and 10,000 hot-tail planned measurements, excluding warmups and initialization. Omit `--complete` for partial diagnostics. The summary lists missing cells.

Every raw NPZ retains the input matrices or their CSC components, actual changing linear terms if any, the encoded plan, durations, API statuses and primal vectors, with the full dual vector for the hot chain. Unused vector slots have NaN padding. The manifest stores hashes of the binary, sources, files and original input bytes. The audit checks these against the plan, regenerates inputs, checks eligibility and the recorded power and load samples, and verifies every solution outside the timing region.

The primary fixed-input screen requires a normalized maximum primal residual of at most 10⁻⁷ and objective distance of at most 10⁻⁶ relative to max(1, |reference objective|). Sparse force sequences are scored on the common condensed objective, with the sparse dynamics checked separately. [The reference solver](../../reference_qp.py) refines a Clarabel active-set suggestion by linear solves and checks the full optimality conditions to absolute tolerance 10⁻⁹. PIQP and the other timed backends do not contribute to this reference. Primary crossover eligibility includes warmups. Two diagnostics keep this warmup requirement and vary the measured-call screen by restoring the tracking constant or adding a 0.01 N first-command criterion. This force threshold is a sensitivity check.

For every hot solution, write z as the negative of the qpOASES upper-row multipliers and use the nonnegative part w = max(0,z). For P positive definite, the dual lower bound is −½(g + Gᵀw)ᵀP⁻¹(g + Gᵀw) − hᵀw. Solve the Cholesky systems outside the timer. Compare the primal objective with this bound using the same relative threshold, check primal feasibility, multiplier signs and unused variable-bound multipliers, and report stationarity and complementarity separately. Independently solve the initial problem and five predetermined measured steps as additional diagnostics. The bound and residuals are floating-point checks.

The analysis writes `summary.json` with counts, sampled machine state, observed sign changes, force errors, option contrasts and tail diagnostics. The per-input records in `cases.json` include separate status and elapsed time for every tail setup and warmup. The CSV files report comparisons by horizon, individual solver cells, direct force differences, all masks and pairwise contrasts, and latency statistics. The analysis never selects an alternative run based on its speed. Its `SHA256SUMS` records the output hashes.

## Manuscript tables

```bash
"$PYTHON" -B -m revision.native.tables "$work/native-analysis/summary.json" \
  --out "$work/native-tables"
```

The table exporter uses only the Python standard library. It verifies the analysis hashes, rejects smoke or incomplete campaigns, checks phase totals and guard acceptance, and reconciles the roster choices with the recorded per-input medians. Use a complete paced campaign for all six tables. The analysis directory itself is also accepted in place of `summary.json`. The output directory must be new. No manuscript files are edited.

| File | Content |
|---|---|
| `native-ratios.tex` | All 19 nominal horizons, the same-solver and roster comparisons, and both online assembly paths |
| `native-costs.tex` | Winning methods by seed, included assembly times and total service times at five horizons |
| `native-options.tex` | Initialization change in both directions, return codes, working-set counts and times |
| `native-toggles.tex` | Ten individual settings changed on each background at both horizons |
| `native-tails.tex` | Attempt and pass counts, median, upper percentiles, maxima, late or unusable calls and separate hot initialization |
| `native-blocks.tex` | Variation among blocks, first-after-break sensitivity and guard samples under the recorded governor |

Each file contains a self-contained table with a label formed by adding `tab:` before the filename stem. The manuscript needs the `booktabs` and `graphicx` packages. The two opening comments in each file identify the source checksum list and summary. The export writes a separate `SHA256SUMS` for the generated LaTeX files.
