#!/usr/bin/env bash
set -euo pipefail
[[ $# == 1 ]] || { echo 'usage: bash revision/auxiliary/build.sh NEW_DIRECTORY' >&2; exit 2; }
: "${CPP_ROOT:?set CPP_ROOT to the existing dependency root}"
export CMAKE_POLICY_VERSION_MINIMUM=3.5
"${PYTHON:-python3}" -B -m revision.auxiliary.build --out "$1"
