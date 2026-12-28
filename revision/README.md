# Reproducing the extended QP study

For the article versions of Figures 1 and 3, run `python3.12 -B -m revision.archived_plots --out archive-panels` in the compact environment at the repository root. This reads the original archived JSON after checking its stored digests. It uses larger labels and distinguishes the two qpOASES option presets from the hot-start configuration. The historical replay remains available unchanged.

Run commands in Bash at the repository root with Python 3.12, without Python optimization flags. Each command creates a new output path. Keep the source tree, recordings and output in distinct directories.

Download `revision-compact.tar.gz` for replay or `revision-raw.tar.gz` for the full audit from the [extended benchmark release](https://github.com/NamDinhRobotics/qp-solver-comparison/releases/tag/revision-2026-12-28). Download `SHA256SUMS` into the same directory. From a new directory containing just these downloads, run `sha256sum --check --ignore-missing SHA256SUMS` and confirm that each file you selected is reported as OK. Use the source at tag `revision-2026-12-28`.

## Identify the evidence

* The [original replay](../README.md) reads the original measurements. The [version 3 comparison](results/v3.json) concerns printed table rows. Van-Nam Dinh's [preprint](https://arxiv.org/abs/2510.21773v3) is an earlier version of the same research.
* The [validation archive](https://github.com/NamDinhRobotics/qp-solver-comparison/releases/tag/validation-2026-12-17) covers seven subsequent checks. [VALIDATION.md](../VALIDATION.md) and [the analysis](../supplementary/statistical_analysis/) use the original definitions for that campaign.
* The article extension has its own [campaign manifest](campaign.json). The two revision archives are alternatives. **revision-compact.tar.gz** contains derived results, their checksums and the simulated feedback histories needed for figures. **revision-raw.tar.gz** contains the selected recordings, including unsuccessful calls within the selected runs. Each includes a file-by-file checksum list. Check the outer file hash against the accompanying release or delivery manifest before extraction.

## Reproduce tables and plots

The full pinned environment is described in [BUILD_NATIVE.md](BUILD_NATIVE.md). No compiler, GPU, robot model download or measurement run is needed for the compact path.

~~~bash
set -euo pipefail
work=$(mktemp -d "$HOME/qp-audit.XXXXXXXX")
python3.12 -m venv "$work/venv"
source "$work/venv/bin/activate"
export audit_work="$work"
export PYTHON="$VIRTUAL_ENV/bin/python" PYTHONDONTWRITEBYTECODE=1
export MPLCONFIGDIR="$work/mpl" XDG_CACHE_HOME="$work/cache"
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1
export NUMEXPR_NUM_THREADS=1 VECLIB_MAXIMUM_THREADS=1 BLIS_NUM_THREADS=1
python -m pip install -r revision/requirements-render.txt
python -m pip check
archive=/path/to/revision-compact.tar.gz
python -B -m revision.bundle --check "$archive"
mkdir "$work/compact"
tar -xzf "$archive" -C "$work/compact"
(cd "$work/compact" && sha256sum -c SHA256SUMS > "$work/compact.log")
python -B -m revision.replay --data "$work/compact/data" \
    --summary "$work/compact/summary" --out "$work/rendered"
~~~

Inspect `$work/rendered/article/tables` for LaTeX fragments and `$work/rendered/article/figures` for PDF plots. The [article cross-checks](article_checks.py) create `$work/rendered/article/article_checks.csv` for the authors' data. Each check includes the audited value, publication precision, decision rule, source file and its checksum. A successful cross-check concerns the specified observations only. Subdirectories also contain machine-readable series, including the individual ratios used to bracket changes of ordering. Plot bytes may vary with fonts. The compact path verifies the provided summaries and renders them. It skips reconstruction from per-call evidence.

## Audit the raw recordings

Extend the rendering environment with the full requirements. The raw path recomputes the summaries, validates the run monitors, checks complete combinations, reconstructs quality metrics and regenerates tables and plots. It replays stored responses offline. Some checks solve reference problems on the CPU. No measured latency is replaced with an offline duration.

~~~bash
python -m pip install -r supplementary/requirements-linux.txt
python -m pip check
raw=/path/to/revision-raw.tar.gz
python -B -m revision.bundle --check "$raw"
mkdir "$work/raw"
tar -xzf "$raw" -C "$work/raw"
(cd "$work/raw" && sha256sum -c SHA256SUMS > "$work/raw.log")
python -B -m revision.replay --data "$work/raw/data" --out "$work/recomputed"
(cd "$work/recomputed/summary" && sha256sum -c SHA256SUMS > "$work/summary.log")
~~~

The default uses exact input reconstruction for the recording environment. Use `--portable` with a **new** output folder to permit numerical comparison of regenerated trajectories and paired inputs where supported. Status codes, original vector digests, timing identities and coverage remain checked. Use `--analysis-only` to omit rendering. Partial runs are for debugging. They cannot produce the full article replay.

## Separate historical checks

Use a local copy of the [v3 PDF](https://arxiv.org/pdf/2510.21773v3) and Poppler's `pdftotext`. The optional `--archive-pdf` also checks a local copy of the initial journal submission. No journal PDF is bundled.

~~~bash
bash run_all.sh "$work/original" --format pdf
python -B -m revision.preprint --tables "$work/original/out" \
    --v3 /path/to/2510.21773v3.pdf --out "$work/rows.json"
~~~

For the 255 horizon, seed and run combinations of the validation study, the paired audit reads the [earlier raw archive](https://github.com/NamDinhRobotics/qp-solver-comparison/releases/download/validation-2026-12-17/evidence.tar.gz) from standard input. It requires exactly 164,073,005 bytes with SHA-256 `43a47a2f5aad4a75f0876279ab941126768d421df1e209cbd5f20516e1a5ece6`. See the [full seven-part audit](../REPRODUCIBILITY.md) for independent regeneration of the public results.

~~~bash
python -B -m revision.public_archive --out "$work/paired.json" < /path/to/evidence.tar.gz
~~~

All ratios in the revised formulation comparison are **sparse divided by condensed**. Some archived files use the reciprocal. The article computes each ratio from matched quantities. A solver-specific change of ordering and a change in which solver attains the lowest median answer different questions.

## What each output checks

| Derived file or directory under `summary/` | Question it answers |
| --- | --- |
| `legacy.json` | Which archived claims can be directly checked from the earlier summaries? |
| [actuation](actuation/README.md) (`actuation.json`) | How does the local spectrum depend on a fixed within-tick delay and the plant discretization? |
| `monitor.json` | Which recording attempts met the quiet-time, placement, temperature and non-overlap tests? Which collector sources were used? |
| [roster](roster/README.md) | In 57 horizon–seed pairs, what changes if all solvers are called through one Python entry point? The 11 packaged adapters and five plugins give 27 attempted solver–form paths. See [latencies](roster/LATENCIES.md) in the rendered `article/roster-times` directory. |
| [native](native/README.md), `rotations.json` | How does including matrix preparation change the measured ordering? Do the three orders agree? Which preset changes matter? |
| [auxiliary](auxiliary/README.md) | How does qpOASES initialize its working set? Untimed counters are checked against the timed ablation. |
| `accuracy.json`, `agreement.json` | Which solver results meet the external screen, absolute residual and command error checks? How does the objective constant affect them? |
| [prox](prox/README.md) | Which bound term causes the infeasibility decision in the pinned releases? Compare passive traces, a single-change diagnostic and a scalar example. |
| [dynamic](dynamic/README.md), [recovery](recovery/README.md) | What changes under active limits, support switches, warm guesses and retries? |
| `stress.json`, `contact.json`, `polygon.json` | Which friction and torque limits bind on Go2? Compare an outer square, inner polygons and a circular cone. The timed pairing uses the square and the 16-gon. |
| `mixed.json`, `supervisor.json` | How often does a delivered command meet the offline requirements and one-millisecond budget together, including recovery? |
| `native/`, `cadence/` | How variable are long service-time series at a stated cadence? The governor was unchanged. |
| [gpu](cuda/README.md) | Do the host, original GPU and warp GPU outputs agree? Compare independent requests and batches. |
| [periodic.json](closed_loop/README.md), [inner-feedback](inner_feedback/README.md), [online](online/README.md), [persistent](persistent/README.md), [force_check.json](closed_loop/FORCE_CHECK.md) | What do imposed delays, delivery decisions and measured solve times change in simulated feedback? |

The units of replication differ. A duration is a call or a batch, successive control inputs form a sequence, and a feedback transition may use a held command. Counterfactual policies sometimes share a solver call. Repeated solves at one state do not add robot configurations. Keep setup, warm-up, ordinary failures and rejected measurement attempts separate.

## Rebuild and record on Linux

Follow [BUILD_NATIVE.md](BUILD_NATIVE.md) first, including the pinned URDF, Python environment and both CUDA targets. Use the same shell and `work` directory. Compile and check the additional CPU adapters in isolation. Keep HPIPM on the Python path **only** for the common entry point, so it cannot change the expected 11 installed adapters in other experiments.

~~~bash
bash build_cpp_bench.sh
export QPBENCH_NATIVE_BINARY="$CPP_ROOT/cpp_bench"
export RICO_AUX_BUILD="$work/aux-build" RICO_HPIPM_ROOT="$work/roster-struct"
export RICO_ROSTER_LIB="$work/roster-native/libroster.so"
bash revision/auxiliary/build.sh "$RICO_AUX_BUILD"
bash revision/roster/structured.sh "$RICO_HPIPM_ROOT"
bash revision/roster/build.sh "$work/roster-native"
data="$work/new-recordings"
mkdir "$data"
(
    source "$RICO_HPIPM_ROOT/activate.sh"
    taskset -c 12 python -B -m revision.roster --run 0 --check-only --out "$data/check-roster-01"
)
python -B -m revision.roster.audit "$data/check-roster-01" --functional --out "$work/check-roster"
taskset -c 12 python -B -m revision.persistent --run 0 --check-only --out "$data/check-persistent-01"
python -B -m revision.persistent.audit "$data/check-persistent-01" --functional --out "$work/check-native"
~~~

The two preflights are untimed. An unsupported path and a numerical failure are different outcomes. Inspect them before recording. The remaining untimed material needs four ProxSuite outputs and the baseline simulated trajectories. Keep the diagnostic wheels outside the active environment.

~~~bash
export EIGEN_DIR="$CPP_ROOT/src/eigen"
for id in 2 4; do
    wheel="$work/wheel-$id"
    probe="$work/probe-$id"
    python -m pip install --no-deps --only-binary=:all: --target "$wheel" "proxsuite==0.8.$id"
    bash revision/prox/build.sh "$probe" "$wheel"
    python -B revision/prox/run.py "$probe" --wheel-root "$wheel" --out "$data/run-prox08$id-02"
    python -B revision/prox/scalar.py "$probe" --wheel-root "$wheel" --out "$data/scalar-prox08$id-02"
done
python -B -m revision.closed_loop --out "$data/closed-loop-01"
python -B -m revision.closed_loop --verify "$data/closed-loop-01"
python -B -m revision.inner_feedback --base "$data/closed-loop-01" --out "$data/inner-feedback-01"
python -B -m revision.collect --data "$data"
~~~

The final command above **prints** the recording plan. Read it before running. The published Linux profile expects AC power, a package temperature sensor, CPU frequency and throttle counters, P-core logical CPU 4 with sibling 5 and E-core logical CPU 12 without SMT, the powersave governor, and a compatible NVIDIA device for GPU jobs. These checks are specific to the recorded laptop. On other hardware use a separately identified local protocol and describe any change. Do not turn off a failed guard and mix those observations into this campaign.

~~~bash
python -B -m revision.collect --data "$data" --execute
python -B -m revision.replay --data "$data" --new-recording --out "$work/new-analysis"
~~~

To collect one group, add e.g. `--only sweep`. Predecessors are needed for the mixed stream and the paired friction test (stress), and for the auxiliary diagnostic (ablation). The collector never reopens a run directory for writing. To continue an interrupted collection, preserve the failed folder and select the remaining labels with `--only` in a separate campaign where appropriate. The `--new-recording` option records the changed scope in `summary/scope.json`. It keeps the data, coverage, guard and numerical checks while bypassing the comparison to the authors' exact snapshot counts. The article tables still require compatible cases, successful reference solves and supported return values. If a new campaign fails those checks, preserve its evidence and inspect the per-module summaries. You can compare a new analysis to the published outcomes separately with `python -B -m revision.snapshot_claims --summary "$work/new-analysis/summary" --out "$work/comparison.json"`. A difference in observed latency or coverage can legitimately fail that comparison.

## Timing and source provenance

Each guarded process obtains an exclusive advisory lock. The recorder samples activity every five seconds. Collection starts after 24 consecutive samples with less than 0.8 busy cores in total, the target core and its sibling below 12% activity, AC power, package temperature below 80 °C and no target-core throttle increment. During collection, sustained activity elsewhere, excessive sibling activity, temperature reaching 90 °C, thermal throttling, loss of AC or a governor change excludes the attempt. GPU runs also monitor external compute contexts. A sampled guard cannot rule out all short interruptions. No governor settings are changed. The [guard](guard.py) and [offline eligibility check](check_guard.py) document the limits.

The third fresh feedback run ended with a complete eligible monitor decision. Its SSH output stream closed before the guard could write the selection label. We restored only that label after independently verifying the guard and the file digests. Attempts interrupted before their first measured sample are listed separately in the monitor history. We used new directories for subsequent attempts.

For each selected recording, `accepted.txt` identifies one complete trial. The trial contains `begin.json`, `decision.json`, `load.csv` and the data. `revision.provenance` checks hashes of sources on each recording path. Entire directory snapshots in guard metadata can differ because unrelated analysis and test files evolved during the study. The copies in [recording_sources](recording_sources) retain the initial guard and problem collector used before pacing and deferred imports were added. Fresh runs use the corresponding modes of the current collector.

The excluded-run index shows the interpreter name in place of the local virtual environment path. The original recording digests are retained.

`revision.bundle` packages accepted recordings in the manifest and the designated untimed evidence. It excludes launch consoles, partial attempts, pilot data and unselected runs. The original trial data are preserved in the working archive. [Unused monitors](results/unused-monitors.json) contains the sampled load records and monitor settings for the other trials of the authors' campaign. It includes the SHA-256 digests of the three original monitor files, with only the guard digest retained from each source list. Run `python -B -m revision.history --out "$work/unused.json"` to check the original exclusions. The historical list is independent of any new campaign. Solver failures, ineligible answers, timeouts and slow calls **inside** an accepted study remain part of that study.

## Regression checks and packaging

A full test with real fixtures uses the native build, Linux environment, raw data and a verified replay. Keep `audit_work` set to the folder containing the extracted raw archive and the reconstructed summaries, even if the native build steps reassign `work`. In a new shell, set both variables explicitly and activate the built environment. Do not source HPIPM into the shell running the regression tests.

~~~bash
python -B -m revision.regression --data "$audit_work/raw/data" --summary "$audit_work/recomputed/summary" \
    --out "$work/regression"
python -B -m revision.bundle --data "$audit_work/raw/data" --out "$work/revision-raw.tar.gz"
python -B -m revision.bundle --data "$audit_work/raw/data" --summary "$audit_work/recomputed/summary" \
    --out "$work/revision-compact.tar.gz"
~~~

The regression driver fails on a missing suite, a skipped test or an error. Its timings describe test execution only. The raw and compact archives have distinct manifests. Always extract them in different directories. To verify either without unpacking, run `python -B -m revision.bundle --check /path/to/file.tar.gz`.
