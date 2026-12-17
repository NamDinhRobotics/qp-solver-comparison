# Supplementary validation on Linux

These are new measurements for the comparison at `7bdd5cc`. The eight original JSON files and the paper replay remain independent. To reproduce the submitted tables and plots, see [the original instructions](README.md). To examine the new studies, see the [results and limitations](VALIDATION.md) and [protocol](supplementary/PROTOCOL.md).

## Rebuild in isolation

The recorded host used Ubuntu 26.04.1 x86-64, Python 3.12.13, GCC/G++ 15.2.0, Linux 7.0.0-48-generic and a Core i7-13650HX. The Linux package list describes this environment. It includes packages installed alongside the required solvers. Native HPIPM and the qpSWIFT C sources are pinned separately. The previous local qpSWIFT Python extension is unnecessary for this implementation. Use a Haswell-compatible AVX2/FMA processor for these native flags. Install Git, Make, CMake, pkg-config, a C/C++17 toolchain, Python development headers and venv support first.

In a fresh checkout, run these in a single Bash shell. The build directories go outside the checkout. The commands require network access for packages, native sources and the robot model.

```bash
set -eu
work=$(mktemp -d)
python3.12 -m venv "$work/venv"
source "$work/venv/bin/activate"
export PYTHON="$VIRTUAL_ENV/bin/python"
"$PYTHON" -m pip install -r supplementary/requirements-linux.txt
source reproducibility/native-refs.sh
export CPP_ROOT="$work/native" CMAKE_POLICY_VERSION_MINIMUM=3.5
bash build_deps.sh
bash build_cpp_bench.sh
export QPBENCH_NATIVE_BINARY="$CPP_ROOT/cpp_bench"
bash supplementary/structured_solvers/build.sh "$work/structured"
source "$work/structured/activate.sh"

git clone --no-checkout https://github.com/unitreerobotics/unitree_ros.git "$work/unitree"
git -C "$work/unitree" show 267182b8521c8d6a631bab1fe63836873237a525:robots/go2_description/urdf/go2_description.urdf > "$work/go2.urdf"
export GO2_URDF="$work/go2.urdf"
"$PYTHON" -c 'from supplementary.robot_model_validation.model import load; load()'
"$PYTHON" -m pip check
```

The Go2 loader checks the file SHA-256. An existing copy at that revision is sufficient. For package and measurement details see the [shared OSQP library](supplementary/interface_ablation/README.md), [OCP and sparse adapters](supplementary/structured_solvers/README.md) and [Go2 snapshots](supplementary/robot_model_validation/README.md).

## Test and measure

Use one physical performance core and leave its SMT sibling idle. CPU 4 and sibling 5 were used here with intel_pstate, powersave and AC power. Check the topology on the target laptop. The guard requires Linux /proc/stat, x86_pkg_temp, AC/online and per-core throttle counters. Missing sensors prevent execution. Timing on another machine is a separate replication.

```bash
export QPBENCH_CPUS=4 OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1
export BLIS_NUM_THREADS=1 NUMEXPR_NUM_THREADS=1 PYTHONDONTWRITEBYTECODE=1
bash tests/run_regression.sh
"$PYTHON" -m unittest discover -s supplementary -t . -p 'test*.py' -v
bash run_validation.sh "$work/experiment"
```

Each guard takes an exclusive user lock. A fresh process starts after 24 consecutive five-second observations below 0.8 busy CPU equivalents overall, 12% on the target and sibling, and 80 °C. During collection any sample with at least one busy CPU equivalent outside the target, sibling utilization of at least 25%, package temperature at least 90 °C, loss of AC or a target throttle increment excludes the entire block. The launcher retains its log and retries an excluded block in a new directory up to two times. It stops on a software error. Sensors sample every five seconds and can miss short disturbances. The host has no hard real-time isolation or frequency lock.

The launcher runs native seed 0 and the first five-study block, then repeats this order for seeds 1 and 2. The order inside the block rotates. The native study has a dedicated process because of its long cold calls. The seventh study resamples these six recordings and verifies them. Existing directories are rejected. Keep every excluded run separate. In a recovered campaign, pass only complete eligible directories to the analysis in the order below.

## Audit existing evidence

An evidence directory has three suite roots followed by three native roots, each containing `decision.json`, `load.csv` and `data/`. An export may omit compiler binaries and console logs. A generic Python executable name in a decision file replaces the original absolute interpreter path. All measurement files remain byte identical. Use the source revision associated with the data.

For an offline audit use Python 3.12 and NumPy 2.5.5. Set `EVIDENCE` to the unpacked evidence directory. The abbreviated names below are the portable archive names. For a new campaign substitute the actual accepted paths printed by the launcher, such as `suite-0-1` and `hotstart_validation-0-1`.

```bash
blocks=("$EVIDENCE"/suite-{0,1,2} "$EVIDENCE"/hot-{0,1,2})
python -m supplementary.statistical_analysis ./audit-new "${blocks[@]}"
```

To regenerate and verify inputs on the measurement stack, use the same single-thread exports, dependencies and Go2 file as for measurement. The checks compare exact input hashes, so numerical libraries and CPU dispatch can matter.

```bash
taskset -c "$QPBENCH_CPUS" "$PYTHON" -m supplementary.statistical_analysis \
  ./audit-numerical-new "${blocks[@]}" --numerical
```

This second pass regenerates MPC and robot matrices, verifies the interface inputs and reference optima, recomputes distances from saved solver vectors where available, and solves all measured native perturbations independently. The OSQP interface comparison records vector digests and in-process distances. The native files retain objective and constraint summaries per step. Neither file contains full solution vectors for post hoc reconstruction. The offline pass validates pairing and saved scores but cannot re-solve references without the numerical stack.

The analysis writes an index of file hashes. Its `guards.json` and `provenance.json` record timing eligibility and input identities. A partial analysis without a complete index is ineligible. There are no preselected winners or required timing ratios for a successful run.

## Check the published summaries

From the repository root, verify the contents of a matching unpacked evidence directory and compare the portable audit with the numerical summaries. Use the archived recordings for this exact comparison. New measurements will differ in time.

```bash
(cd "$EVIDENCE" && sha256sum -c SHA256SUMS)
python -m supplementary.statistical_analysis.verify_export ./audit-new supplementary/results
python -m supplementary.statistical_analysis.tables supplementary/results ./tables-new.md
python -m supplementary.statistical_analysis.figure supplementary/results ./sensitivity-new.svg
```

The plot requires Matplotlib. The numerical audit additionally contains independent native optima and distances to them. The portable comparison excludes those fields and checks all shared values, the numerical table text and both indexes. The raw archive excludes private console logs, native libraries and absolute interpreter paths.

A second reader uses only the standard library and the Python statistics module. It starts from the extracted measurements, checks the guard samples, counts successful and unsuccessful calls and recomputes the headline solver-selection and paired comparisons independently of the main analysis.

```bash
python -m supplementary.statistical_analysis.independent "$EVIDENCE" supplementary/results
```
