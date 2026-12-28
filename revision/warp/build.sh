#!/usr/bin/env bash
set -euo pipefail
dir=$1
python -B -m revision.warp.generate --out "$dir"
bash "$dir/build.sh" "$dir/bin"
