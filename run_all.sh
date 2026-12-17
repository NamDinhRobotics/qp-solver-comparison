#!/usr/bin/env bash
# The default path replays the submitted tables from the original inputs.
# Fresh measurements are explicit and have a separate output schema.
set -euo pipefail
HERE="$(cd "$(dirname "$0")" && pwd -P)"
py="${PYTHON:-python3}"
export PYTHONDONTWRITEBYTECODE=1
case "${1:-}" in
  --measure)
    shift
    export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1
    export BLIS_NUM_THREADS=1 VECLIB_MAXIMUM_THREADS=1 NUMEXPR_NUM_THREADS=1
    exec "$py" "$HERE/repro_pipeline.py" "$@"
    ;;
  --paper) shift ;;
esac
exec "$py" "$HERE/paper_replay.py" "$@"
