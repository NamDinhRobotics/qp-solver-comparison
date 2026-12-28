#!/usr/bin/env bash
set -euo pipefail
: "${CUDA_HOME:?set CUDA_HOME to your CUDA toolkit directory}"
dir=${1:?supply a new directory}
mkdir -- "$dir"
src=$(cd "$(dirname "$0")" && pwd)/wbc.cu
compiler=${CUDAHOSTCXX:-g++}
arch=${GPU_ARCH:-sm_89}
flags=(-ccbin "$compiler" -O3 -std=c++17 "-arch=$arch" -Xcompiler=-march=native -cudart=static)
"$CUDA_HOME/bin/nvcc" --version > "$dir/nvcc.txt"
"$compiler" --version > "$dir/compiler.txt"
"$CUDA_HOME/bin/nvcc" "${flags[@]}" "$src" -o "$dir/wbc_gpu"
printf '%s\n' "-O3 -std=c++17 -arch=$arch -Xcompiler=-march=native -cudart=static" > "$dir/flags.txt"
sha256sum "$src" "$dir/wbc_gpu" | awk '{print $1}' > "$dir/hashes.txt"
