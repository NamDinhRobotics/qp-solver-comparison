# Dense plugins for the common Python interface

The three plugins call [the native cold solver implementations](../native/solvers.cpp)
through one C ABI and `ctypes`. They cover dense condensed problems with a
positive definite Hessian and finite inequality data. They accept no
equalities, separate variable bounds or initial values. Solver registration
is local to the recording process. The standard PIQP plugin remains in use.
The bridge does not register or expose a PIQP method.

## Build and check on Linux

Use the isolated Linux Python environment and the existing
[pinned native dependency installation](../native/README.md). Run from the
repository root on the measurement host. Choose a new output directory.
The build uses the existing Git objects, CMake, GNU binutils and a C++17
compiler. It does not download packages or install files into the dependency
tree.

```bash
set -eu
export PYTHON="$VIRTUAL_ENV/bin/python"
export CPP_ROOT="$work/native"
build="$work/roster-build"
bash revision/roster/build.sh "$build"
export RICO_ROSTER_LIB="$build/libroster.so"
"$PYTHON" -B -m unittest -v revision.roster.test_bridge
```

The script verifies the five locked commits and the native installation's
file digests before and after compilation. It takes `eiquadprog-fast.cpp`
from the pinned Git object. The driver uses `-O3 -DNDEBUG -std=c++17`,
`-march=native` by default, single-threaded Eigen, position-independent code
and hidden C++ symbols. The GNU linker checks for undefined symbols and
forbids text relocations. Only the three named C entry points may be exported.

An actual shared link tests whether the installed static qpOASES archive is
usable. If it fails with an incompatible relocation, the script builds a
private static archive from the same pinned commit with
`CMAKE_POSITION_INDEPENDENT_CODE=ON`. The new CMake tree, objects and
temporary archive are confined to the fresh build directory and removed on
exit. Any other link failure stops the build. The output keeps the probe log,
`libroster.so` and `build.json`. The manifest includes the original and
linked archive digests, archive selection, compiler flags, source hashes,
commits, ABI, binary hash and the ten option differences read from the
compiled qpOASES library. `bridge.prepare()` checks the manifest, loads the
library before the measurement loop and returns this metadata with the
manifest digest. A different binary requires a fresh Python process.

## Call and measurement boundary

`bridge.solve(name, P, q, G, h)` returns `(x, success, status, iterations)`.
The decision vector is absent on failure. Inputs are converted to aligned
row-major float64 arrays inside the call. C++ copies them to owned Eigen
storage and checks finiteness before passing them to the same fresh solver
implementations used by the native sweep. The wrapper includes conversion,
copies, object creation, solve, primal extraction, status handling and
destruction. The internal native API duration is discarded. The sole
measurement used for this comparison is the surrounding common Python
timer. Accuracy is checked outside it.

| Plugin | Initialization | Successful status | Iterations |
|---|---|---|---|
| `qpmad` | fresh `qpmad::Solver`, defaults | `qpmad:code=0` | unavailable |
| `eiquadprog` | fresh `EiquadprogFast`, defaults | `eiquadprog:code=0` | unavailable |
| `qpoases_mpc` | fresh `QProblem`, all ten MPC options, `PL_NONE` | `qpOASES:init=0,primal=0,mask=1023` | returned `nWSR`, cap 10,000 |

The native status and qpOASES extraction code are retained separately in
the status string. A primal code of −1 means extraction was not attempted.
Bridge errors include an additional negative return and diagnostic.
No C++ exception crosses into Python. The tests cover manifest identity,
invalid input and contradictory constraints, a known active inequality
with noncontiguous read-only arrays, and an independent KKT check on the
seed-zero condensed MPC problem at horizon 10.
