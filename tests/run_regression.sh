#!/usr/bin/env bash
set -euo pipefail
HERE=$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")/.." && pwd)
PYTHON=${PYTHON:-python3}
CXX=${CXX:-g++}
cd "$HERE"
"$PYTHON" -S paper_replay.py --verify-only
"$PYTHON" -m unittest discover -s tests -p 'test_*.py' -v
bash tests/test_repro_dependency.sh
if [[ -f tests/test_dependency_integration.sh ]]; then
  bash tests/test_dependency_integration.sh
fi
work=$(mktemp -d)
trap 'rm -rf -- "$work"' EXIT
"$CXX" -std=c++17 -O2 -Wall -Wextra -pedantic -I . tests/test_native_stats.cpp -o "$work/native_stats"
"$work/native_stats"
bash -n run_all.sh build_deps.sh build_cpp_bench.sh repro_dependency.sh
"$PYTHON" -S paper_replay.py --verify-only
