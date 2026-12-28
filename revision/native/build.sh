#!/usr/bin/env bash
# A new directory per build. No writes to the dependency trees.
set -euo pipefail
if [[ $# != 1 ]]; then echo "Usage: bash revision/native/build.sh NEW_BUILD_DIR" >&2; exit 2; fi
here=$(cd "$(dirname "$0")" && pwd -P)
repo=$(cd "$here/../.." && pwd -P)
: "${CPP_ROOT:?build the standard pinned native dependencies first}"
: "${QPSWIFT_SRC:?supply pinned qpSWIFT source}"
piqp=${PIQP_ROOT:-$CPP_ROOT/src/piqp}
cc=${CC:-gcc}
cxx=${CXX:-g++}
py=${PYTHON:-python3}
arch=${QPBENCH_NATIVE_ARCH:-native}
deps=$(cd "$CPP_ROOT/current" && pwd -P)
test ! -e "$CPP_ROOT/build_incomplete"
test -s "$deps/build_provenance.json"
test -s "$deps/install/lib/libqpOASES.a"
source "$repo/reproducibility/native-refs.sh"
pinned(){
    [[ $(git -C "$1" rev-parse HEAD) == "$2" ]]
    [[ -z $(git -C "$1" status --porcelain --untracked-files=all -- include src) ]]
}
pinned "$piqp" bcb7c4ea4a0e5396f4f347e084fc77761f5319e6
pinned "$QPSWIFT_SRC" 24608b671d0e7ecde4d14ee8530d1656d6940fd1
pinned "$CPP_ROOT/src/eiquadprog" "$EIQUADPROG_REF"
check(){
    grep -Fxq "$1 $2" "$deps/versions.txt" || { echo "$1 commit differs from native lock"; exit 2; }
}
check eigen "$EIGEN_REF"; check qpmad "$QPMAD_REF"; check qpOASES "$QPOASES_REF"
check eiquadprog "$EIQUADPROG_REF"; check jrl-cmakemodules "$JRL_CMAKEMODULES_REF"
mkdir -- "$1"
out=$(cd "$1" && pwd -P)
cflags=(-std=gnu11 -O3 -DNDEBUG "-march=$arch")
cxxflags=(-std=c++17 -O3 -DNDEBUG "-march=$arch" -DEIGEN_DONT_PARALLELIZE -DPIQP_STD_OPTIONAL -DPIQP_STD_FILESYSTEM -DRICO_HAVE_SWIFT)
"$cc" --version > "$out/cc.txt"
"$cxx" --version > "$out/cxx.txt"
printf '%s\n' "${cflags[@]}" > "$out/cflags.txt"
printf '%s\n' "${cxxflags[@]}" > "$out/cxxflags.txt"
printf '%s %s\n' piqp "$(git -C "$piqp" rev-parse HEAD)" qpSWIFT "$(git -C "$QPSWIFT_SRC" rev-parse HEAD)" > "$out/versions.txt"
cat "$deps/versions.txt" >> "$out/versions.txt"
swift_bridge="$repo/supplementary/structured_solvers/swift.c"
sources=("$here"/*.hpp "$here"/*.cpp "$here/build.sh" "$swift_bridge" "$CPP_ROOT/src/eiquadprog/src/eiquadprog-fast.cpp")
sha256sum "${sources[@]}" > "$out/check-build-inputs"
includes=(-I "$deps/install/include/eigen3" -I "$deps/install/include" -I "$piqp/include")
objects=()
for src in "$swift_bridge" "$QPSWIFT_SRC"/src/*.c; do
    obj="$out/c-${#objects[@]}.o"
    "$cc" "${cflags[@]}" -I "$QPSWIFT_SRC/include" -c "$src" -o "$obj"
    objects+=("$obj")
done
for src in "$here"/{main,solvers,swift,piqp_dense,piqp_sparse}.cpp "$CPP_ROOT/src/eiquadprog/src/eiquadprog-fast.cpp"; do
    echo "Building $(basename "$src")"
    obj="$out/$(basename "$src").o"
    "$cxx" "${cxxflags[@]}" "${includes[@]}" -c "$src" -o "$obj"
    objects+=("$obj")
done
"$cxx" "${cxxflags[@]}" "${objects[@]}" "$deps/install/lib/libqpOASES.a" -lm -o "$out/rico-native"
sha256sum --check "$out/check-build-inputs" >/dev/null
"$out/rico-native" --options > "$out/options.txt"
"$py" -B - "$out" "$deps" <<'PY'
from pathlib import Path
import hashlib, json, sys
from datetime import datetime, timezone
out, deps = map(Path,sys.argv[1:])
def sha(p): return hashlib.sha256(p.read_bytes()).hexdigest()
required=json.loads((deps/'build_provenance.json').read_text())['installed_files_sha256']
if any(sha(deps/'install'/p)!=v for p,v in required.items()):
    raise ValueError('Native installation changed')
options=[]
for row in (out/'options.txt').read_text().splitlines():
    i,field,d,m=row.split()
    options.append(dict(bit=int(i),option=field,default=float(d),mpc=float(m)))
if len(options)!=10 or any(x['default']==x['mpc'] for x in options):
    raise ValueError('unexpected qpOASES options')
record=dict(binary=sha(out/'rico-native'), executable='rico-native',
            created_utc=datetime.now(timezone.utc).isoformat(),
            options=options, provenance=sha(deps/'build_provenance.json'),
            libqpOASES=sha(deps/'install/lib/libqpOASES.a'),
            versions=dict(l.split() for l in (out/'versions.txt').read_text().splitlines()),
            sources={Path(l[1]).name:l[0] for l in (line.split(None,1) for line in (out/'check-build-inputs').read_text().splitlines())})
for k in ('cc','cxx','cflags','cxxflags'):
    record[k]=(out/(k+'.txt')).read_text().splitlines()
with (out/'build.json').open('x') as f: json.dump(record,f,indent=2)
PY
echo "Built $out/rico-native"
