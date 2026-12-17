#!/usr/bin/env bash
# Linux x86-64. Run with a private Python environment activated.
set -euo pipefail
if [[ $# -ne 1 || -z "${VIRTUAL_ENV:-}" ]]; then
  echo 'Activate an isolated venv and supply a new build directory.' >&2
  exit 2
fi
mkdir -- "$1"
work="$(cd "$1" && pwd -P)"
prefix="$work/install"
export CMAKE_POLICY_VERSION_MINIMUM=3.5
fetch() {
  local project="$1" sha="$2" dest="$work/${1##*/}"
  git clone --no-checkout "https://github.com/$project.git" "$dest"
  git -C "$dest" checkout --detach "$sha"
  test "$(git -C "$dest" rev-parse HEAD)" = "$sha"
}
fetch giaf/blasfeo 1fe2654d7a1c645b8c0bca4c20c4cc32267c2212
fetch giaf/hpipm 3ec6782cadf6b071840b7f9461b0a7c9b9f11a77
fetch qpSWIFT/qpSWIFT 24608b671d0e7ecde4d14ee8530d1656d6940fd1
cmake -S "$work/blasfeo" -B "$work/build-blasfeo" -DCMAKE_BUILD_TYPE=Release \
  -DCMAKE_INSTALL_PREFIX="$prefix" -DBUILD_SHARED_LIBS=ON -DTARGET=X64_INTEL_HASWELL \
  -DBLASFEO_EXAMPLES=OFF -DBLAS_API=OFF
cmake --build "$work/build-blasfeo" -j2
cmake --install "$work/build-blasfeo"
cmake -S "$work/hpipm" -B "$work/build-hpipm" -DCMAKE_BUILD_TYPE=Release \
  -DCMAKE_INSTALL_PREFIX="$prefix" -DBLASFEO_PATH="$prefix" -DBUILD_SHARED_LIBS=ON -DTARGET=AVX
cmake --build "$work/build-hpipm" -j2
cmake --install "$work/build-hpipm"
"$VIRTUAL_ENV/bin/python" -m pip install --no-build-isolation "$work/hpipm/interfaces/python/hpipm_python"
printf 'export QPSWIFT_SRC=%q\nexport LD_LIBRARY_PATH=%q${LD_LIBRARY_PATH:+:$LD_LIBRARY_PATH}\n' \
  "$work/qpSWIFT" "$prefix/lib" >"$work/activate.sh"
printf 'Source %q before running the structured comparison.\n' "$work/activate.sh"
