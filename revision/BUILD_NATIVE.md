# Rebuild the CPU and CUDA executables

Use one Bash shell on x86-64 Linux. Start at the root of the complete source package. The base commit alone lacks `revision/`. These commands stage a clean base and add the supplied directory in a new, executable workspace. If you already have the complete tree, keep the `work` assignment and skip the clone, checkout, copy and `cd`.

~~~bash
set -euo pipefail
work=$(mktemp -d "$HOME/qp-rebuild.XXXXXXXX")
test -f revision/native/build.sh
git clone --no-checkout https://github.com/NamDinhRobotics/qp-solver-comparison.git "$work/code"
git -C "$work/code" checkout --detach b3d1d6b965a5feaf31a07e59e9e517a32709fd0b
cp -R revision "$work/code/revision"
cd "$work/code"
~~~

Use Git, Make, CMake, pkg-config, GNU coreutils, tar, GCC/G++ with C++17 support, Python 3.12 with venv and development headers, and network access for the sources and wheels. The recorded native build used GCC/G++ 15.2.0 and CMake 4.2.3. The recordings used Python 3.12.13 and Linux `7.0.0-56-generic`. The [package list](../supplementary/requirements-linux.txt) supplies the Python environment for recording and checks.

~~~bash
python3.12 -m venv "$work/venv"
source "$work/venv/bin/activate"
export PYTHON="$VIRTUAL_ENV/bin/python" PYTHONDONTWRITEBYTECODE=1
export MPLCONFIGDIR="$work/mpl" XDG_CACHE_HOME="$work/cache" CUDA_CACHE_PATH="$work/cuda-cache"
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1
export BLIS_NUM_THREADS=1 NUMEXPR_NUM_THREADS=1 VECLIB_MAXIMUM_THREADS=1
"$PYTHON" -m pip install -r supplementary/requirements-linux.txt
"$PYTHON" -m pip check
~~~

## CPU

[build_deps.sh](../build_deps.sh) obtains the following repositories at the [locked commits](../reproducibility/native-refs.sh). Source the lock before building. Strict mode requires full commit IDs.

| Upstream | Commit |
| --- | --- |
| [Eigen](https://gitlab.com/libeigen/eigen.git) | `0688b92c9ce45b31fe8f095b5493f6ad7cf8165d` |
| [qpmad](https://github.com/asherikov/qpmad.git) | `11602ec9f87a62a97ba8318ebd81da6646f3c631` |
| [qpOASES](https://github.com/coin-or/qpOASES.git) | `2a576ab7f5761918b66b726f55097855b73ee54b` |
| [eiquadprog](https://github.com/stack-of-tasks/eiquadprog.git) | `b48ba02fbd57eed786146e6ebde4aa5a0daf4ebe` |
| [jrl-cmakemodules](https://github.com/jrl-umi3218/jrl-cmakemodules.git) | `d587f6dbeb7fd40ec4b1986b3f53d9dafe420b35` |

The [native builder](native/build.sh) reads PIQP 0.8.1 headers and compiles the qpSWIFT C sources with [the C bridge](../supplementary/structured_solvers/swift.c). The recorded build used a local mirror of the qpSWIFT upstream shown below. Keep the Git metadata and leave the source trees clean.

~~~bash
export CPP_ROOT="$work/native" PIQP_ROOT="$work/piqp-src" QPSWIFT_SRC="$work/qpswift-src"
export CC=gcc CXX=g++ CMAKE=cmake BUILD_JOBS=2 QPBENCH_NATIVE_ARCH=native
export CMAKE_POLICY_VERSION_MINIMUM=3.5 QPBENCH_REQUIRE_LOCK=1
source reproducibility/native-refs.sh
bash build_deps.sh
git clone --no-checkout https://github.com/PREDICT-EPFL/piqp.git "$PIQP_ROOT"
git -C "$PIQP_ROOT" checkout --detach bcb7c4ea4a0e5396f4f347e084fc77761f5319e6
git clone --no-checkout https://github.com/qpSWIFT/qpSWIFT.git "$QPSWIFT_SRC"
git -C "$QPSWIFT_SRC" checkout --detach 24608b671d0e7ecde4d14ee8530d1656d6940fd1
export RICO_NATIVE_BUILD="$CPP_ROOT/revision_build3"
bash revision/native/build.sh "$RICO_NATIVE_BUILD"
"$PYTHON" -B -m unittest revision.native.test_native
~~~

`build_deps.sh` defaults to `$PWD/cpp`. The native builder requires `CPP_ROOT` and `QPSWIFT_SRC` and defaults `PIQP_ROOT` to `$CPP_ROOT/src/piqp`. Keep `$CPP_ROOT/current`, its `build_provenance.json` and the source trees together. `RICO_NATIVE_BUILD` points to the directory containing `rico-native` and `build.json`. Use a fresh directory for each build. The builder checks installed file digests and the ten qpOASES preset differences. Both C and C++ use `-O3 -DNDEBUG -march=native` by default. Eigen parallelism is disabled. Compiler versions, flags, commit IDs, source hashes and executable SHA-256 are in `build.json` and each native recording's `manifest.json` under `build`.

## CUDA

Provide a CUDA Toolkit with `nvcc`, headers and the static CUDA runtime, plus a compatible host compiler. The baseline used CUDA 12.9 (V12.9.86), conda-forge G++ 13.4.0-20 and a GeForce RTX 4050 Laptop GPU (SM 8.9). Set `CUDA_HOME` to the absolute toolkit prefix. The builders default to `CUDAHOSTCXX=g++` and `GPU_ARCH=sm_89`. This example selects the recorded compiler layout. Set `CUDAHOSTCXX` explicitly if the compiler is elsewhere.

~~~bash
: "${CUDA_HOME:?Set CUDA_HOME to the toolkit prefix}"
export CUDA_HOME GPU_ARCH=sm_89
export CUDAHOSTCXX="${CUDAHOSTCXX:-$CUDA_HOME/bin/x86_64-conda-linux-gnu-g++}"
bash revision/cuda/build.sh "$work/cuda_build"
bash revision/warp/build.sh "$work/warp_build"
export RICO_CUDA="$work/cuda_build/wbc_gpu"
export RICO_WARP_BINARY="$work/warp_build/bin/wbc_gpu"
"$PYTHON" -B -m unittest revision.warp.test_warp
sha256sum revision/cuda/wbc.cu "$RICO_CUDA" "$work/warp_build/wbc.cu" "$RICO_WARP_BINARY"
~~~

Both use `-O3 -std=c++17 -arch=sm_89 -Xcompiler=-march=native -cudart=static`. The [warp generator](warp/generate.py) verifies four frozen files, replaces the kernel and changes both launch widths from 64 to 32. Keep `warp_build` intact, including `variant.json`. Each executable has adjacent `nvcc.txt`, `compiler.txt`, `flags.txt` and `hashes.txt`. The two SHA-256 lines cover the translation unit and executable in that order. Compare these source digests before interpreting any recording.

| CUDA translation unit | SHA-256 |
| --- | --- |
| `revision/cuda/wbc.cu` | `054fd0ad5b175cf0e6fdde08ab86e08b5d7e2b374250e2fa19f65cc2d6985df9` |
| `$work/warp_build/wbc.cu` | `6d3d402b7b5ab720bedc35ebd85e3992ed12a57136cc77884e28e2e4ca1e8f67` |

Each CUDA recording saves its source and executable digests in `design.json`. Native CPU targeting and toolkit differences can change binary hashes across rebuilds.

## Before recording

The CUDA inputs require the [Go2 model](../supplementary/robot_model_validation/README.md). The loader checks SHA-256 `7d19fe48e2e689ee1a032ab99f2a4a8b671d87e73de48d3e65811682a5b48b9e`. The last command prints a plan without launching measurements.

~~~bash
git clone --no-checkout https://github.com/unitreerobotics/unitree_ros.git "$work/unitree"
export GO2_URDF="$work/go2.urdf"
git -C "$work/unitree" show 267182b8521c8d6a631bab1fe63836873237a525:robots/go2_description/urdf/go2_description.urdf > "$GO2_URDF"
"$PYTHON" -B -c 'from supplementary.robot_model_validation.model import load; load()'
"$PYTHON" -B -m revision.collect --data "$work/data" --only sweep cuda warp
~~~

The [collector](collect.py) selects each CPU from `campaign.json` and uses `RICO_NATIVE_BUILD` for CPU, `RICO_CUDA` for baseline CUDA and `RICO_WARP_BINARY` for the warp job. It maps the latter to `RICO_CUDA` in the child process. A [direct warp recording](warp/README.md) requires that mapping in its own environment. Guarded GPU runs require an NVIDIA driver and `nvidia-smi`. Check [CPU placement](campaign.json), Linux sensors and [recording instructions](native/README.md) before executing the plan.
