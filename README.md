# Convex QP solvers for real-time control

Code and data for *Formulation, defaults, and interfaces: a reproducible computational comparison of convex QP solvers for real-time control*.

Three sets of evidence answer different questions.

| Study | Scope | Reproduction |
| --- | --- | --- |
| Original comparison | Fourteen solvers. All 82 printed rows from the original Tables 3–12 match the [earlier preprint of this work by Van-Nam Dinh, v3](https://arxiv.org/abs/2510.21773v3). | [Original replay](#recreate-the-original-comparisons-numerical-tables-and-plots) and [row check](revision/results/v3.json) |
| Public validation | [Seven additional checks](VALIDATION.md), including HPIPM, qpSWIFT and intermediate horizons. | [Release validation-2026-12-17](https://github.com/NamDinhRobotics/qp-solver-comparison/releases/tag/validation-2026-12-17) and [instructions](REPRODUCIBILITY.md) |
| Extended journal study | Common solver entry point, native construction costs, solver diagnostics, contact changes, deadline performance, CUDA and simulated feedback. | [Release revision-2026-12-28](https://github.com/NamDinhRobotics/qp-solver-comparison/releases/tag/revision-2026-12-28) with both archives and checksums, and [reproduction guide](revision/README.md) |

For the revised article start with the [revision guide](revision/README.md). The original scripts below keep the original numbering and archived measurements. The studies use different timing boundaries. Do not pool their samples.

## Recreate the original comparison's numerical tables and plots

Run from the repository root with Python 3.12. A downloaded source ZIP also works. The replay reads the original JSON files locally. It needs no solver, compiler, GPU, LaTeX installation or manuscript.

```bash
python3.12 -m venv .venv
. .venv/bin/activate
python -m pip install -r requirements-replay.txt
bash run_all.sh
```

Open **`qpbench_run/out/INDEX.md`**. It links the nine LaTeX fragments and five plots. Tables 3 and 4 share a file. The adjacent `paper_report.json` lists the input hashes, row counts, solver sets and operands for selected ratios. Use a new directory for each replay. Existing output is protected.

| Paper | Output | Archived input |
|---|---|---|
| Tables 3–4 | `tab_timing.tex` | `results.json` |
| Table 5 | `tab_accuracy.tex` | `results.json` |
| Table 6 | `tab_matched.tex` | `matched_tolerance.json` |
| Tables 7–8 | `tab_wsctl.tex`, `tab_osqpct.tex` | `warmstart_controlled.json` |
| Table 9 | `tab_native.tex` | `cpp_results.json`, horizons from `results.json` |
| Tables 10–11 | `tab_overhead.tex`, `tab_proxqp.tex` | `results.json` |
| Table 12 | `tab_gpu.tex` | `gpu_floor.json`, `cpp_results.json` |
| Figures 2–3 | `bench_horizon`, `fig_crossover` | `results.json` |
| Figure 4 | `fig_budget` | `results.json`, `cpp_results.json` |
| Figure 5 | `fig_pareto` | `results.json` |
| Figure 6 | `fig_defaults` | `cpp_results.json`, `warmstart_controlled.json` |

The replay also checks `seed_study.json`, `wbc_urdf.json` and `proxqp_recheck_macos.json`. Tables 1–2, the separate Figure 1 experiment and the Figure 7 decision diagram are outside these emitters.

### What is checked

* `bash run_all.sh --verify-only` checks all eight [input hashes](reproducibility/HISTORICAL_ARTIFACT_CHECKSUMS.sha256) with the Python standard library.
* The default command also checks [nine fragment hashes](reproducibility/paper_tables.sha256) against the original emitters at [c0fefbe](https://github.com/NamDinhRobotics/qp-solver-comparison/tree/c0fefbed89a6d5fd8384a32bba1d34a6e541053d), parses 82 table rows and checks the plot file signatures. Fonts and rendering can vary across platforms.
* With a searchable local copy of the submission and Poppler's `pdftotext`, optionally check all 82 displayed rows. This step compares row labels, printed values and symbols in table order. It excludes captions, headings, graphics, prose and unrounded precision. The PDF stays local. `--format pdf` selects the plot format independently.

```bash
bash run_all.sh pdf-check --pdf "/path/to/manuscript.pdf" --format pdf
# Alternatively, compare a PDF to the rows already generated above.
python paper_check.py qpbench_run/out "/path/to/manuscript.pdf"
```

## Reading the archived measurements

The replay preserves the original labels and numbers for traceability. The checks establish agreement with the saved data. They cannot recover missing attempts or validate a runtime on another computer.

| Where | How to interpret the result |
|---|---|
| Tables 3–5 and Figure 3 | The Python harness used the final solve for status and quality. Earlier failures cannot be counted from these summaries. The HiGHS QP method is active set despite the legacy “IP/simplex” label. |
| Figure 3 | The crossing near horizon 14 interpolates between 10 and 20 using the fastest available backend for each form. Restricting both to the nine backends successful everywhere yields no crossing at the sampled horizons. Run `python archive_sensitivity.py` for each backend and both rosters. Neither comparison enforces matched accuracy. |
| Table 6 | The original objective reference averages several solvers, including some also scored against it. Equal requested tolerances can yield different residuals. The report lists the contributors. |
| Table 7 and Figure 7 | At a 0.597% median step DAQP has 24.76× cold/reset and 1.22× reset/warm. The 1.56× reset/warm factor belongs to ProxQP. PIQP has no warm leg in this experiment. |
| Table 8 | OSQP's 6.49× is reset/warm at a 0.126% step with both check intervals fixed at 1. Changing the interval is a different comparison. |
| Table 9 | The 228.41× ratio at horizon 40 compares cold default and MPC settings. Hot MPC p99 is 33.816 ms. The old hot objective was evaluated with the original linear term even though the solve used a perturbed one. `python reference_qp.py` checks the original and last perturbed problems independently with SciPy and Clarabel. |
| Table 10 | The small-QP measurement includes solving, setup and Python dispatch. It does not isolate wrapper cost. |
| Table 11 | The archived threshold sweep also set `eps_abs=1e-9`. The default label refers to the infeasibility threshold. The separate ProxQP check records the installed settings. |
| Table 12 | Launch time includes scaling eight doubles and synchronizing. The round trip transfers 23,808 bytes in each direction. The serial CPU comparison scales a single Cholesky median by batch size. These are component measurements. |
| Go2 check | Read the first three free-flyer acceleration components as linear and the next three as angular. The original diagnostic labels reversed them. The uniform 33.5 Nm limit is a benchmark choice. |

## Collect independent measurements

`bash run_all.sh` now defaults to archive replay. **Use `--measure` for new experiments.** The generator in `problems.py` and all eight archived JSON files are preserved. Fresh measurements record individual attempts, failures, settings and residuals. They evaluate the actual perturbed objective, pair hot and reset inputs, and exclude the solver being scored from the numerical reference. Quality checks can suppress a speed ratio. The [original implementation](https://github.com/NamDinhRobotics/qp-solver-comparison/tree/c0fefbed89a6d5fd8384a32bba1d34a6e541053d) remains available for inspection.

On Linux with Python 3.12, Git, CMake, a C++17 compiler and network access to the dependency repositories, use a separate environment. The smoke profile tests installation and data flow. Use the full profile on an idle machine for timing.

```bash
python3.12 -m venv .bench
. .bench/bin/activate
export PYTHON="$VIRTUAL_ENV/bin/python"
python -m pip install -r requirements-prospective.in
. reproducibility/native-refs.sh
export CMAKE_POLICY_VERSION_MINIMUM=3.5
bash run_all.sh --measure new-smoke --profile smoke
QPBENCH_NATIVE_BINARY="$PWD/new-smoke/native/cpp_bench" bash tests/run_regression.sh
bash run_all.sh --measure new-full --profile full
```

* Each measurement directory must be new. Check `run_manifest.json`, `logs/` and `out/measurement_report.md` for stage status, skipped components and solver failures. A completed run can include numerical failures. The replay never imports those directories.
* Use `QPBENCH_CPUS` to specify an allowed Linux CPU set for measured workers. The launcher requests single-threaded numerical libraries. Host load, frequency and thermal state still matter.
* Add `--with-urdf` for the optional Go2 check after installing `pin` and `robot_descriptions` with access to the robot model. Add `--with-gpu` for the optional GPU study with compatible CuPy and CUDA. Both are opt-in.
* For a completed full run, `python reviewer.py new-full new-summary.json` verifies the measurement hashes and computes additional diagnostics. `python render_review.py new-summary.json new-figures` renders the new analysis separately.
* `requirements.txt` is a partial historical record. Versions for DAQP, highspy and quadprog were missing. The native refs and `requirements-prospective.in` are for new runs. Keep the observed `environment_observed.txt` and build manifests with any new measurements.

[MIT license](LICENSE) · [Citation](CITATION.cff)
