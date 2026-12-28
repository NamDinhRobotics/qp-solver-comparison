#!/usr/bin/env bash
# Isolated HPIPM support for the common Python interface. Never install into the base interpreter.
set -eu -o pipefail
[[ $# == 1 && -n "${VIRTUAL_ENV:-}" ]] || {
  echo 'Activate the Linux venv and supply a new build directory.' >&2
  exit 2
}
mkdir -- "$1"
work="$(cd "$1" && pwd -P)"
prefix="$work/install"
export CMAKE_POLICY_VERSION_MINIMUM=3.5
extract_tree() {
  local name="$1" rev="$2" upstream="https://github.com/giaf/$1.git"
  if [[ -n "${ROSTER_MIRRORS:-}" ]]; then
    upstream="$ROSTER_MIRRORS/$name"
  fi
  git clone --no-hardlinks --no-checkout "$upstream" "$work/$name"
  git -C "$work/$name" checkout --detach "$rev"
  test "$(git -C "$work/$name" rev-parse HEAD)" = "$rev"
  printf '%s %s\n' "$name" "$rev" >> "$work/commits.txt"
}
extract_tree blasfeo 1fe2654d7a1c645b8c0bca4c20c4cc32267c2212
extract_tree hpipm 3ec6782cadf6b071840b7f9461b0a7c9b9f11a77
cmake -S "$work/blasfeo" -B "$work/build-blasfeo" -DCMAKE_BUILD_TYPE=Release \
  -DCMAKE_INSTALL_PREFIX="$prefix" -DBUILD_SHARED_LIBS=ON -DTARGET=X64_INTEL_HASWELL \
  -DBLASFEO_EXAMPLES=OFF -DBLAS_API=OFF
cmake --build "$work/build-blasfeo" -j2
cmake --install "$work/build-blasfeo"
cmake -S "$work/hpipm" -B "$work/build-hpipm" -DCMAKE_BUILD_TYPE=Release \
  -DCMAKE_INSTALL_PREFIX="$prefix" -DBLASFEO_PATH="$prefix" -DBUILD_SHARED_LIBS=ON -DTARGET=AVX
cmake --build "$work/build-hpipm" -j2
cmake --install "$work/build-hpipm"
"$VIRTUAL_ENV/bin/python" -B -m pip install --no-index --no-deps --no-build-isolation \
   --target "$work/python" "$work/hpipm/interfaces/python/hpipm_python"
(
 cd "$work"
 sha256sum install/lib/libhpipm.so install/lib/libblasfeo.so python/hpipm_python/*.py > SHA256SUMS
)
printf 'export LD_LIBRARY_PATH=%q${LD_LIBRARY_PATH:+:$LD_LIBRARY_PATH}\nexport PYTHONPATH=%q${PYTHONPATH:+:$PYTHONPATH}\n' \
 "$prefix/lib" "$work/python" >"$work/activate.sh"
source "$work/activate.sh"
"$VIRTUAL_ENV/bin/python" -B -c 'import ctypes, hpipm_python; ctypes.CDLL("libhpipm.so"); print("HPIPM import OK")'
