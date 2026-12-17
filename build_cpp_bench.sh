#!/usr/bin/env bash
set -euo pipefail
ROOT="${CPP_ROOT:-$PWD/cpp}"
ROOT="$(cd "$ROOT" && pwd -P)"
SRC="$ROOT/src"
HERE="$(cd "$(dirname "$0")" && pwd -P)"
PY="${PYTHON:-python3}"
mkdir "$ROOT/.build_lock" || { echo 'Native build lock exists; inspect it before retrying.' >&2; exit 1; }
trap 'rmdir "$ROOT/.build_lock"' EXIT
trap 'exit 130' INT
trap 'exit 143' TERM
test ! -e "$ROOT/build_incomplete"
DEPS="$(cd "$ROOT/current" && pwd -P)"
test -s "$DEPS/versions.txt"
printf '%s\n' "$$" > "$ROOT/binary_build_incomplete"
"$PY" - "$DEPS/versions.txt" <<'PY'
import pathlib, re, sys
rows=[line.split() for line in pathlib.Path(sys.argv[1]).read_text().splitlines()]
if len(rows)!=5 or any(len(r)!=2 for r in rows) or {r[0] for r in rows}!={'eigen','qpmad','qpOASES','eiquadprog','jrl-cmakemodules'}:
    raise SystemExit('Invalid dependency manifest roster')
if any(not re.fullmatch(r'[0-9a-f]{40}',r[1]) for r in rows):
    raise SystemExit('Invalid dependency manifest SHA')
PY
check_sources() {
  local name sha current state
  while read -r name sha; do
    current=$(git -C "$SRC/$name" rev-parse 'HEAD^{commit}')
    [[ $current == "$sha" ]]
    state=$(git -C "$SRC/$name" status --porcelain --untracked-files=all)
    [[ -z $state ]]
  done < "$DEPS/versions.txt"
}
check_sources
stage=$(mktemp -d "$ROOT/bin.XXXXXX")
CXX="${CXX:-g++}"
"$CXX" --version > "$stage/compiler.txt"
flags=(-O3 -DNDEBUG "-march=${QPBENCH_NATIVE_ARCH:-native}" -std=c++17)
printf '%s\n' "${flags[@]}" > "$stage/compiler_flags.txt"
"$PY" - "$HERE" "$ROOT" "$stage" "$DEPS" <<'PY'
import hashlib, json, pathlib, shutil, sys
here,root,stage,deps=map(pathlib.Path,sys.argv[1:])
def digest(path): return hashlib.sha256(path.read_bytes()).hexdigest()
source=stage/'source'; source.mkdir()
originals=[here/'cpp_bench.cpp',here/'native_measurement.inc',here/'repro_native_stats.hpp',root/'src/eiquadprog/src/eiquadprog-fast.cpp']
source_inputs={str(p):digest(p) for p in originals}
for path in originals: shutil.copy2(path,source/path.name)
files=list(source.iterdir())+[deps/'versions.txt',deps/'build_provenance.json']
files.extend(p for p in sorted((deps/'install').rglob('*')) if p.is_file())
records={str(p):digest(p) for p in files}
(stage/'inputs.json').write_text(json.dumps(records,indent=2)+'\n')
(stage/'source_inputs.json').write_text(json.dumps(source_inputs,indent=2)+'\n')
PY
"$CXX" "${flags[@]}" "$stage/source/cpp_bench.cpp" "$stage/source/eiquadprog-fast.cpp" \
  -I "$DEPS/install/include/eigen3" -I "$DEPS/install/include" \
  "$DEPS/install/lib/libqpOASES.a" -o "$stage/cpp_bench"
check_sources
"$PY" - "$ROOT" "$stage" "$DEPS" <<'PY'
import hashlib, json, os, pathlib, shutil, sys
from datetime import datetime, timezone
root,stage,deps=map(pathlib.Path,sys.argv[1:])
def digest(p): return hashlib.sha256(p.read_bytes()).hexdigest()
inputs=json.loads((stage/'inputs.json').read_text())
source_inputs=json.loads((stage/'source_inputs.json').read_text())
if any(digest(pathlib.Path(p))!=value for p,value in inputs.items()):
    raise SystemExit('Native build inputs changed while the compiler ran')
if any(digest(pathlib.Path(p))!=value for p,value in source_inputs.items()):
    raise SystemExit('Native source inputs changed while the compiler ran')
record={'schema':2,'kind':'observed_native_binary','historical_version_claim':False,
    'completed_utc':datetime.now(timezone.utc).isoformat(),
    'binary_generation':str(stage),'dependency_generation':str(deps),
    'dependency_manifest_sha256':digest(deps/'versions.txt'),
    'dependency_provenance_sha256':digest(deps/'build_provenance.json'),
    'binary_sha256':digest(stage/'cpp_bench'),'inputs':inputs,'source_inputs':source_inputs,
    'compiler':(stage/'compiler.txt').read_text(),
    'flags':(stage/'compiler_flags.txt').read_text().splitlines()}
(stage/'binary_manifest.json').write_text(json.dumps(record,indent=2)+'\n')
legacy_paths=[name for name in ('cpp_bench','binary_manifest.json')
              if (root/name).exists() and not (root/name).is_symlink()]
if legacy_paths:
    if (root/'binary_current').exists() or (root/'binary_current').is_symlink():
        raise SystemExit('Mixed legacy/generation binary layout needs explicit repair')
    legacy=stage/'previous-layout'; legacy.mkdir()
    for name in legacy_paths: shutil.copy2(root/name,legacy/name)
    tmp=root/'binary_current.pending'
    tmp.symlink_to(str(legacy.relative_to(root)),target_is_directory=True)
    os.replace(tmp,root/'binary_current')
for name in ('cpp_bench','binary_manifest.json'):
    path=root/name
    tmp=root/(name+'.pending')
    if tmp.is_symlink(): tmp.unlink()
    tmp.symlink_to('binary_current/'+name)
    os.replace(tmp,path)
tmp=root/'binary_current.pending'
if tmp.is_symlink(): tmp.unlink()
tmp.symlink_to(stage.name,target_is_directory=True)
os.replace(tmp,root/'binary_current')
# The requesting run receives the generation produced by this invocation;
# another cache user cannot substitute a later current pointer before capture.
if os.getenv('QPBENCH_NATIVE_BUILD_RECEIPT'):
    receipt=pathlib.Path(os.environ['QPBENCH_NATIVE_BUILD_RECEIPT'])
    if not receipt.is_absolute(): raise SystemExit('Native build receipt path must be absolute')
    value={'schema':1,'binary_generation':str(stage),'dependency_generation':str(deps),
           'binary_manifest_sha256':digest(stage/'binary_manifest.json'),
           'binary_sha256':record['binary_sha256']}
    with receipt.open('x') as stream: stream.write(json.dumps(value,indent=2)+'\n')
PY
rm "$ROOT/binary_build_incomplete"
printf 'Native binary generation: %s\n' "$stage"
