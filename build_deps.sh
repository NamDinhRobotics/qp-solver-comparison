#!/usr/bin/env bash
# Successful builds publish immutable generations. A failed build retains the
# preceding manifest; build_incomplete prevents reuse of an uncertain build.
set -euo pipefail
ROOT="${CPP_ROOT:-$PWD/cpp}"
HERE="$(cd "$(dirname "$0")" && pwd -P)"
PY="${PYTHON:-python3}"
CMAKE="${CMAKE:-cmake}"
mkdir -p "$ROOT/src"
ROOT="$(cd "$ROOT" && pwd -P)"
source "$HERE/repro_dependency.sh"
mkdir "$ROOT/.build_lock" || { echo 'Native build lock exists; inspect it before retrying.' >&2; exit 1; }
trap 'rmdir "$ROOT/.build_lock"' EXIT
trap 'exit 130' INT
trap 'exit 143' TERM
printf '%s\n' "$$" > "$ROOT/build_incomplete"
stage=$(mktemp -d "$ROOT/build.XXXXXX")
manifest="$stage/versions.txt"
: > "$manifest"
cd "$ROOT/src"
clone_dependency https://gitlab.com/libeigen/eigen.git eigen "${EIGEN_REF:-}" "$manifest"
clone_dependency https://github.com/asherikov/qpmad.git qpmad "${QPMAD_REF:-}" "$manifest"
clone_dependency https://github.com/coin-or/qpOASES.git qpOASES "${QPOASES_REF:-}" "$manifest"
clone_dependency https://github.com/stack-of-tasks/eiquadprog.git eiquadprog "${EIQUADPROG_REF:-}" "$manifest"
clone_dependency https://github.com/jrl-umi3218/jrl-cmakemodules.git jrl-cmakemodules "${JRL_CMAKEMODULES_REF:-}" "$manifest"
test -f eigen/Eigen/Core
test -f qpmad/include/qpmad/solver.h
test -f eiquadprog/src/eiquadprog-fast.cpp
# Configure the dependencies that generate required headers. qpmad writes its
# config into the source directory, so configure a Git archive of the locked
# commit and keep the cached checkout pristine.
"$CMAKE" -S eigen -B "$stage/eigen-cmake" -DCMAKE_BUILD_TYPE=Release \
  -DCMAKE_INSTALL_PREFIX="$stage/install" -DBUILD_TESTING=OFF -DEIGEN_BUILD_TESTING=OFF \
  -DEIGEN_BUILD_DOC=OFF -DEIGEN_BUILD_BLAS=OFF -DEIGEN_BUILD_LAPACK=OFF
"$CMAKE" --install "$stage/eigen-cmake"
mkdir "$stage/qpmad-source"
git -C qpmad archive --format=tar HEAD | tar -xf - -C "$stage/qpmad-source"
"$CMAKE" -S "$stage/qpmad-source" -B "$stage/qpmad-cmake" -DCMAKE_BUILD_TYPE=Release \
  -DCMAKE_INSTALL_PREFIX="$stage/install" -DCMAKE_PREFIX_PATH="$stage/install" \
  -DCMAKE_FIND_USE_PACKAGE_REGISTRY=OFF -DQPMAD_BUILD_TESTS=OFF \
  -DQPMAD_ENABLE_TRACING=OFF -DQPMAD_USE_HOUSEHOLDER=OFF -DQPMAD_PEDANTIC_LICENSE=OFF
"$CMAKE" --install "$stage/qpmad-cmake"
"$CMAKE" -S eiquadprog -B "$stage/eiquadprog-cmake" -DCMAKE_BUILD_TYPE=Release \
  -DCMAKE_INSTALL_PREFIX="$stage/install" -DCMAKE_PREFIX_PATH="$stage/install" \
  -DCMAKE_FIND_USE_PACKAGE_REGISTRY=OFF -DBUILD_TESTING=OFF -DBUILD_SHARED_LIBS=OFF \
  -DCMAKE_DISABLE_FIND_PACKAGE_jrl-cmakemodules=ON \
  -DFETCHCONTENT_SOURCE_DIR_JRL-CMAKEMODULES="$ROOT/src/jrl-cmakemodules" \
  -DFETCHCONTENT_FULLY_DISCONNECTED=ON -DFETCHCONTENT_UPDATES_DISCONNECTED=ON
"$CMAKE" --build "$stage/eiquadprog-cmake" -j"${BUILD_JOBS:-2}"
"$CMAKE" --install "$stage/eiquadprog-cmake"
"$CMAKE" -S qpOASES -B "$stage/cmake" -DCMAKE_BUILD_TYPE=Release \
  -DCMAKE_INSTALL_PREFIX="$stage/install" -DCMAKE_INSTALL_LIBDIR=lib -DBUILD_SHARED_LIBS=OFF \
  -DQPOASES_BUILD_EXAMPLES=OFF
"$CMAKE" --build "$stage/cmake" --target qpOASES -j"${BUILD_JOBS:-2}"
"$CMAKE" --install "$stage/cmake"
test -s "$stage/install/lib/libqpOASES.a"
test -f "$stage/install/include/qpmad/config.h"
test -f "$stage/install/include/eiquadprog/config.hpp"
"$PY" - "$ROOT" "$stage" <<'PY'
import hashlib, json, os, pathlib, shutil, subprocess, sys
from datetime import datetime, timezone
root, stage = map(pathlib.Path, sys.argv[1:])
def digest(path): return hashlib.sha256(path.read_bytes()).hexdigest()
def output(*argv): return subprocess.check_output(argv, text=True).strip()
names = {'eigen':'EIGEN_REF', 'qpmad':'QPMAD_REF', 'qpOASES':'QPOASES_REF', 'eiquadprog':'EIQUADPROG_REF', 'jrl-cmakemodules':'JRL_CMAKEMODULES_REF'}
rows = [line.split() for line in (stage/'versions.txt').read_text().splitlines()]
if len(rows) != len(names) or any(len(row) != 2 for row in rows) or {row[0] for row in rows} != set(names):
    raise SystemExit('Invalid dependency manifest')
for name,sha in rows:
    source=str(root/'src'/name)
    if output('git','-C',source,'rev-parse','HEAD') != sha or output('git','-C',source,'status','--porcelain','--untracked-files=all'):
        raise SystemExit('Dependency changed during build: '+name)
provenance = {'schema':1, 'kind':'observed_native_build', 'historical_version_claim':False,
 'completed_utc':datetime.now(timezone.utc).isoformat(),
 'strict_refs':os.getenv('QPBENCH_REQUIRE_LOCK') == '1',
 'dependencies':{name:{'requested_ref':os.getenv(names[name]) or None, 'commit':sha,
     'origin':output('git','-C',str(root/'src'/name),'config','--get','remote.origin.url'),
     'effective_origin':output('git','-C',str(root/'src'/name),'remote','get-url','origin'),
     'submodule_status':output('git','-C',str(root/'src'/name),'submodule','status','--recursive'),
     'submodule_policy':'qpmad/doc/gh-pages and qpOASES/external/ThirdParty-Mumps are excluded from this dense build'}
     for name,sha in rows},
 'cmake_version':output(os.getenv('CMAKE','cmake'),'--version'),
 'qpmad_configuration_source':'Git archive of the recorded commit; generated headers are outside the cache',
 'cmake_cache_sha256':{str(p.relative_to(stage)):digest(p) for p in sorted(stage.rglob('CMakeCache.txt'))},
 'installed_files_sha256':{str(p.relative_to(stage/'install')):digest(p) for p in sorted((stage/'install').rglob('*')) if p.is_file()},
 'static_library_sha256':digest(stage/'install/lib/libqpOASES.a')}
(stage/'build_provenance.json').write_text(json.dumps(provenance, indent=2)+'\n')
# Snapshot a pre-patch layout before changing either public path. During its
# migration, compatibility links resolve to the old bytes until one final
# current-pointer replacement publishes the new generation.
legacy = stage/'previous-layout'
legacy_paths = [name for name in ('versions.txt','install')
                if (root/name).exists() and not (root/name).is_symlink()]
if legacy_paths:
    if (root/'current').exists() or (root/'current').is_symlink():
        raise SystemExit('Mixed legacy/generation layout needs explicit repair')
    legacy.mkdir()
    for name in legacy_paths:
        if (root/name).is_dir(): shutil.copytree(root/name,legacy/name,symlinks=True)
        else: shutil.copy2(root/name,legacy/name)
    tmp=root/'current.pending'
    tmp.symlink_to(str(legacy.relative_to(root)),target_is_directory=True)
    os.replace(tmp,root/'current')
for name in ('versions.txt','install'):
    path=root/name
    if path.is_dir() and not path.is_symlink():
        shutil.move(str(path),str(stage/('previous-'+name)))
    tmp=root/(name+'.pending')
    if tmp.is_symlink(): tmp.unlink()
    tmp.symlink_to('current/'+name, target_is_directory=(name=='install'))
    os.replace(tmp,path)
tmp=root/'current.pending'
if tmp.is_symlink(): tmp.unlink()
tmp.symlink_to(stage.name, target_is_directory=True)
os.replace(tmp,root/'current')
PY
rm "$ROOT/build_incomplete"
printf 'Native dependency generation: %s\n' "$stage"
