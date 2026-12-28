#!/usr/bin/env bash
# Fresh output only. Do not reconfigure or install into CPP_ROOT.
set -euo pipefail
if [[ $# != 1 ]]; then echo "Usage: bash revision/roster/build.sh NEW_BUILD_DIR" >&2; exit 2; fi
here=$(cd "$(dirname "$0")" && pwd -P)
repo=$(cd "$here/../.." && pwd -P)
: "${CPP_ROOT:?use the standard pinned native dependency root}"
root=$(cd "$CPP_ROOT" && pwd -P)
deps=$(cd "$root/current" && pwd -P)
source "$repo/reproducibility/native-refs.sh"
py=${PYTHON:-python3}
cxx=${CXX:-g++}
cmake=${CMAKE:-cmake}
arch=${QPBENCH_NATIVE_ARCH:-native}
export LC_ALL=C
test "$(uname -s)" = Linux
test ! -e "$root/build_incomplete"
test -s "$deps/build_provenance.json"
test -s "$deps/install/lib/libqpOASES.a"
test "$(git -C "$root/src/qpOASES" rev-parse HEAD)" = "$QPOASES_REF"
test "$(git -C "$root/src/eiquadprog" rev-parse HEAD)" = "$EIQUADPROG_REF"
mkdir -- "$1"
out=$(cd "$1" && pwd -P)
work=$(mktemp -d "$out/.compile.XXXXXXXX")
trap 'if [[ "$work" == "$out"/.compile.* ]]; then rm -rf -- "$work"; fi' EXIT
cd "$repo"
git -C "$root/src/eiquadprog" show "$EIQUADPROG_REF:src/eiquadprog-fast.cpp" > "$work/eiquadprog-fast.cpp"

inputs() {
    "$py" -B - "$deps" "$work" <<'PY'
import json, sys
from pathlib import Path
from revision.roster import bridge as b
deps, work = map(Path, sys.argv[1:])
provenance = deps/'build_provenance.json'
meta = json.loads(provenance.read_text())
versions = dict(row.split() for row in (deps/'versions.txt').read_text().splitlines())
if versions != b.pins() or versions != {k:v['commit'] for k,v in meta['dependencies'].items()}:
    raise SystemExit('native dependency revision mismatch')
files = meta['installed_files_sha256']
actual = {str(p.relative_to(deps/'install')): b.digest(p)
          for p in sorted((deps/'install').rglob('*')) if p.is_file()}
if files != actual or files['lib/libqpOASES.a'] != meta['static_library_sha256']:
    raise SystemExit('installed dependency files differ from the native manifest')
print(json.dumps(dict(versions=versions, sources=b.sources(), provenance=b.digest(provenance),
                      eiquadprog_fast=b.digest(work/'eiquadprog-fast.cpp'),
                      original_archive=meta['static_library_sha256']), sort_keys=True))
PY
}
inputs > "$work/before.json"
flags=(-std=c++17 -O3 -DNDEBUG "-march=$arch" -DEIGEN_DONT_PARALLELIZE
       -fPIC -fvisibility=hidden -fvisibility-inlines-hidden)
includes=(-I "$deps/install/include/eigen3" -I "$deps/install/include")
objects=()
for src in "$here/bridge.cpp" "$here/../native/solvers.cpp" "$work/eiquadprog-fast.cpp"; do
    obj="$work/$(basename "$src").o"
    echo "Compiling $(basename "$src")"
    "$cxx" "${flags[@]}" "${includes[@]}" -c "$src" -o "$obj"
    objects+=("$obj")
done
cat > "$work/exports.map" <<'MAP'
{ global: rico_roster_abi; rico_roster_options; rico_roster_solve; local: *; };
MAP
ldflags=(-shared -Wl,-z,defs -Wl,-z,text -Wl,--exclude-libs,ALL)
link() {
    "$cxx" "${ldflags[@]}" "-Wl,--version-script=$work/exports.map" \
        "${objects[@]}" "$1" -lm -o "$work/libroster.so"
}
archive="$deps/install/lib/libqpOASES.a"
mode=pinned-shared-link
if ! link "$archive" >"$out/link-probe.log" 2>&1; then
    if ! grep -Eqi 'recompile with -fPIC|relocation.*(shared object|can ?not be used)' "$out/link-probe.log"; then
        cat "$out/link-probe.log" >&2
        exit 1
    fi
    mode=private-pic-rebuild
    echo "Pinned archive failed the shared-link check. Building a private PIC archive."
    mkdir "$work/qpOASES"
    git -C "$root/src/qpOASES" archive --format=tar "$QPOASES_REF" | tar -xf - -C "$work/qpOASES"
    "$cmake" -S "$work/qpOASES" -B "$work/pic" -DCMAKE_BUILD_TYPE=Release \
        -DCMAKE_CXX_COMPILER="$cxx" -DCMAKE_INSTALL_PREFIX="$work/unused" \
        -DCMAKE_INSTALL_LIBDIR=lib -DBUILD_SHARED_LIBS=OFF -DQPOASES_BUILD_EXAMPLES=OFF \
        -DCMAKE_POSITION_INDEPENDENT_CODE=ON -DCMAKE_EXPORT_COMPILE_COMMANDS=ON
    "$cmake" --build "$work/pic" --target qpOASES -j"${BUILD_JOBS:-2}"
    archive=$(find "$work/pic" -type f -name libqpOASES.a -print -quit)
    test -s "$archive"
    link "$archive"
fi
readelf -d "$work/libroster.so" > "$work/dynamic.txt"
if grep -q TEXTREL "$work/dynamic.txt"; then echo 'Text relocations in shared object' >&2; exit 1; fi
nm -D --defined-only "$work/libroster.so" > "$work/symbols.txt"
inputs > "$work/after.json"
cmp "$work/before.json" "$work/after.json"
printf '%s\n' "${flags[@]}" > "$work/cxxflags.txt"
printf '%s\n' "${ldflags[@]}" -Wl,--version-script=exports.map -lm > "$work/ldflags.txt"
"$cxx" --version > "$work/compiler.txt"
"$cmake" --version > "$work/cmake.txt"
"$py" -B - "$work" "$out" "$mode" "$archive" <<'PY'
from datetime import datetime, timezone
import json, os, shlex, subprocess, sys
from pathlib import Path
from revision.roster import bridge as b
work, out = map(Path, sys.argv[1:3])
mode, archive = sys.argv[3], Path(sys.argv[4])
lib = work/'libroster.so'
def lines(name): return (work/name).read_text().splitlines()
symbols = sorted(line.split()[-1] for line in lines('symbols.txt'))
if symbols != ['rico_roster_abi', 'rico_roster_options', 'rico_roster_solve']:
    raise SystemExit('unexpected dynamic exports ' + str(symbols))
probe = ('import ctypes as c,sys; d=c.CDLL(sys.argv[1]); '
         'sys.exit(d.rico_roster_options() if d.rico_roster_abi()==1 else 3)')
text = subprocess.check_output([sys.executable, '-B', '-c', probe, str(lib)], text=True)
options = []
for row in text.splitlines():
    n, name, default, mpc = row.split()
    options.append(dict(bit=int(n), option=name, default=float(default), mpc=float(mpc)))
pic_flags = []
if mode == 'private-pic-rebuild':
    commands = json.loads((work/'pic/compile_commands.json').read_text())
    # CMake exports all targets, including unrelated test executables with PIE.
    # Require one PIC compile command for every member of the linked archive.
    def obj(row):
        argv = shlex.split(row['command'])
        return Path(argv[argv.index('-o') + 1])
    commands = [r for r in commands if 'qpOASES.dir' in obj(r).parts]
    members = subprocess.check_output(['ar', 't', str(archive)], text=True).splitlines()
    if sorted(members) != sorted(obj(row).name for row in commands):
        raise SystemExit('private archive member list differs from qpOASES target')
    if not commands or any('-fPIC' not in shlex.split(row['command']) for row in commands):
        raise SystemExit('missing PIC flag in private build')
    pic_flags = [t for t in shlex.split(commands[0]['command'])
                 if t.startswith(('-D', '-f', '-O', '-g', '-m', '-std=', '-W'))]
meta = json.loads((work/'before.json').read_text())
meta.update(schema=1, abi=1, library=lib.name, binary=b.digest(lib), settings=b.SETTINGS,
            created_utc=datetime.now(timezone.utc).isoformat(),
            archive_mode=mode, linked_archive=b.digest(archive), pic_cxxflags=pic_flags,
            probe_sha256=b.digest(out/'link-probe.log'), options=options, exports=symbols,
            cxx=lines('compiler.txt')[0], cmake=lines('cmake.txt')[0],
            cxxflags=lines('cxxflags.txt'), ldflags=lines('ldflags.txt'))
b.verify(meta, lib)
lib.rename(out/lib.name)
with (out/'build.json').open('x') as f:
    json.dump(meta, f, indent=2, allow_nan=False)
    f.write('\n')
os.environ['RICO_ROSTER_LIB'] = str(out/lib.name)
identity = b.prepare()
print(mode, 'manifest', identity['manifest_sha256'])
PY
printf 'export RICO_ROSTER_LIB=%q\n' "$out/libroster.so"
