#!/usr/bin/env bash
set -euo pipefail
HERE="$(cd "$(dirname "$0")/.." && pwd)"
source "$HERE/repro_dependency.sh"
tmp=$(mktemp -d); trap 'rm -rf "$tmp"' EXIT
cd "$tmp"
git init -q upstream
git -C upstream -c user.name=Test -c user.email=test@example.invalid commit --allow-empty -qm one
one=$(git -C upstream rev-parse HEAD)
git -C upstream -c user.name=Test -c user.email=test@example.invalid commit --allow-empty -qm two
two=$(git -C upstream rev-parse HEAD)
url="$tmp/upstream"
: > manifest
clone_dependency "$url" dep "$one" manifest
[[ $(cat manifest) == "dep $one" ]]
: > manifest
clone_dependency "$url" dep "$two" manifest
[[ $(cat manifest) == "dep $two" ]]
: > manifest
# Exercise both policies explicitly even in a strict parent shell.
if QPBENCH_REQUIRE_LOCK=1 clone_dependency "$url" dep '' manifest; then exit 1; fi
[[ ! -s manifest ]]
QPBENCH_REQUIRE_LOCK=0 clone_dependency "$url" dep '' manifest
[[ $(cat manifest) == "dep $two" ]]
touch dep/dirty
if clone_dependency "$url" dep "$one" manifest; then exit 1; fi
rm dep/dirty
if QPBENCH_REQUIRE_LOCK=0 clone_dependency "$url" dep invalid_ref manifest; then exit 1; fi
[[ $(cat manifest) == "dep $two" ]]
echo PASS
