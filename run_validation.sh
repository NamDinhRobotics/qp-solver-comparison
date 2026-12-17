#!/usr/bin/env bash
# Standalone Intel/Linux campaign. See REPRODUCIBILITY.md for system and native dependencies.
set -euo pipefail
if [[ $# != 1 ]]; then echo 'Usage: bash run_validation.sh NEW_DIRECTORY' >&2; exit 2; fi
mkdir -- "$1"
dest=$(cd "$1" && pwd -P)
cd "$(dirname "$0")"
py="${PYTHON:-python3}"
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 BLIS_NUM_THREADS=1
export VECLIB_MAXIMUM_THREADS=1 NUMEXPR_NUM_THREADS=1 PYTHONDONTWRITEBYTECODE=1
export QPBENCH_CPUS="${QPBENCH_CPUS:-4}"
: "${QPBENCH_NATIVE_BINARY:?Build cpp_bench and export QPBENCH_NATIVE_BINARY first}"
: "${QPSWIFT_SRC:?Set QPSWIFT_SRC to the pinned qpSWIFT checkout}"
test -x "$QPBENCH_NATIVE_BINARY"
"$py" -S paper_replay.py --verify-only
"$py" -c 'import osqp,piqp,daqp,clarabel,hpipm_python,proxsuite,pinocchio,qpsolvers
from supplementary.robot_model_validation.model import load
from repro_config import EXPECTED_SOLVERS
assert not set(EXPECTED_SOLVERS)-set(qpsolvers.available_solvers)
load()'
hot=()
blocks=()
for i in 0 1 2; do
  for group in hotstart_validation suite; do
    attempt=0
    while true; do
      attempt=$((attempt+1))
      path="$dest/$group-$i-$attempt"
      code=0
      "$py" -m supplementary.quiet "$path" "$group" "$i" || code=$?
      if [[ $code == 0 ]]; then break; fi
      if [[ $code != 75 || $attempt -ge 3 ]]; then exit "$code"; fi
    done
    if [[ $group == suite ]]; then blocks+=("$path"); else hot+=("$path"); fi
  done
done
"$py" -m supplementary.statistical_analysis "$dest/analysis" "${blocks[@]}" "${hot[@]}" --numerical
"$py" -S paper_replay.py --verify-only
