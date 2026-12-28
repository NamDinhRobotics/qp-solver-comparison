# Why a feasible condensed QP may be reported as primal infeasible

This experiment evaluates ProxSuite 0.8.2 and 0.8.4. It captures the quantities the
solver actually tests. Rebuilding from the corresponding Python wheel headers
gives a C++ control, an observed solver and an explicitly labelled sign change
in a private copy. A separate call to the installed Python solver checks the
original interface. The code records statuses and numerical quantities only.
It collects no timings.

## Running

From the repository root, use the single-thread environment in
[REPRODUCIBILITY.md](../../REPRODUCIBILITY.md), Python 3.12, NumPy, SciPy,
Clarabel and the Eigen headers at the pinned revision. Use the Linux x86-64
binary wheels below. The model generator and reference code are the same
for both builds. Run one Python process per release to avoid module caching.
All build directories and recording directories must be new.

~~~bash
set -eu
PYTHON="$(command -v python)"
export PYTHON
# EIGEN_DIR can also point directly to the directory containing Eigen/Core.
export EIGEN_DIR="$CPP_ROOT/src/eigen"
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1
export PYTHONDONTWRITEBYTECODE=1
dir="$(mktemp -d)"
for id in 2 4; do
  "$PYTHON" -m pip install --no-deps --only-binary=:all: \
      --target "$dir/w$id" "proxsuite==0.8.$id"
  bash revision/prox/build.sh "$dir/build$id" "$dir/w$id"
  "$PYTHON" revision/prox/run.py "$dir/build$id" --wheel-root "$dir/w$id" --out "$dir/mpc$id"
  "$PYTHON" revision/prox/scalar.py "$dir/build$id" --wheel-root "$dir/w$id" --out "$dir/scalar$id"
  "$PYTHON" revision/prox/verify.py "$dir/mpc$id"
  "$PYTHON" revision/prox/scalar.py --check "$dir/scalar$id"
done
"$PYTHON" revision/prox/digest.py "$dir/mpc2" "$dir/mpc4" --scalar "$dir/scalar2" "$dir/scalar4"
"$PYTHON" revision/prox/first_step.py "$dir/mpc2" "$dir/mpc4"
"$PYTHON" revision/prox/test_prox.py
~~~

To audit the four [reference rows](reference_rows.csv) against
the revision recordings, set `data` to the directory holding the four
recordings. Omit `--out` for a read-only check. This script tests the exact
claims in the paper, so independent builds with different solver outcomes
may fail these assertions even when their raw data pass `verify.py`.

~~~bash
python revision/prox/audit.py "$data/run-prox082-02" "$data/run-prox084-02" \
  --scalar "$data/scalar-prox082-02" "$data/scalar-prox084-02" \
  --out "$dir/verified"
~~~

The wheel root can also be the virtual environment that contains precisely one
matching installation. For a small diagnostic run add `--horizons 10` to
run.py. The digest requires all four horizons. The optional Python wheel
comparison is enabled by `--wheel-root`. Omitting it leaves the C++ tests
intact and the output explicitly reports zero Python controls.

| Linux x86-64 cp312 wheel | SHA-256 of wheel |
|---|---|
| proxsuite-0.8.2-0-cp312-cp312-manylinux_2_28_x86_64.whl | 7e3d08fbcb194a1903b762fd2de0035b02422ea83485a1bdff68a0c56af22083 |
| proxsuite-0.8.4-0-cp312-cp312-manylinux_2_28_x86_64.whl | 59118dc429f986c5877016652331defd2489b0db6e5df49538c04059b4be6c9a |

[prepare.py](prepare.py) verifies the full header tree for each release. It
copies the headers twice and modifies only the private observed copy. Each
insertion requires an exact single source match. The pristine headers are
compiled separately. The manifest records both header digests, the Eigen
digest, compiler, flags, source and binary hashes. No compiler flag enabling
unsafe floating-point transformations is used. The observed run must retain
the exact result vectors, status, reported iterations and settings of the
pristine run. The signed run must retain the same first direction as the
observed run. A discrepancy fails verification.

## Cases and controls

All MPC profiles use the same seed-0 condensed problem at N = 10, 20, 30 and
40. The sparse backend receives the same C, H and vectors in sparse storage.
The dynamics are still eliminated. The experiment therefore separates backend
choice from the sparse optimal-control formulation in the main study.

Each N has 36 profiles across the dense and sparse backends. Each backend has
the following 18 profiles.

| Profiles per backend | Conditions |
|---:|---|
| 12 | Three scaling rules × two lower-bound representations × default threshold or 10⁻⁶ |
| 2 | Original scaling and one-sided constraints at 10⁻⁵ or 10⁻⁹ |
| 2 | Original, one-sided and internal Ruiz equilibration disabled, default or 10⁻⁶ |
| 2 | Deliberately infeasible control with default or 10⁻⁶, original one-sided rows |

All other profiles use default Ruiz equilibration. For each profile the
runner executes pristine, observed and sign-change C++ solves. Selected
profiles also use the matching Python extension. With both releases and the
full grid the design is 288 profiles including 32 deliberately infeasible
controls. The repeated variants are deterministic numerical checks on the
same problem data at each horizon.

* **Row scaling.** Multiply row i of C and both finite bounds by 1,
  1/‖Cᵢ‖₂ or 1/max(‖Cᵢ‖₂, |uᵢ|). These three strictly positive scalings
  preserve the feasible set. Compare primal residuals in the original units.
* **Bounds.** For one-sided rows the dense API omits the lower bound. The
  sparse API receives an explicit vector of minus infinity. See
  [sparse/model.hpp](https://github.com/Simple-Robotics/proxsuite/blob/v0.8.2/include/proxsuite/proxqp/sparse/model.hpp#L54-L72)
  and [sparse/wrapper.hpp](https://github.com/Simple-Robotics/proxsuite/blob/v0.8.2/include/proxsuite/proxqp/sparse/wrapper.hpp#L277-L284).
  The sparse lower-bound vector has dynamic length and omission can leave it
  empty. Passing a complete vector avoids relying on that behavior. Both
  [dense](https://github.com/Simple-Robotics/proxsuite/blob/v0.8.2/include/proxsuite/proxqp/dense/helpers.hpp#L628-L637)
  and [sparse](https://github.com/Simple-Robotics/proxsuite/blob/v0.8.2/include/proxsuite/proxqp/sparse/workspace.hpp#L697-L708)
  workspaces clamp the effective lower bound to −10²⁰ before equilibration.
  The finite variant uses −301 in original units. Feasibility requires
  5 ≤ f_z ≤ 250 and |fₓ|, |fᵧ| ≤ 0.6 f_z. Each friction row is at least
  −1.2 f_z ≥ −300. The two normal rows are also above −301, so adding
  these lower bounds cannot change the feasible polytope.
* **Strict feasible witness.** Every contact force equals (0, 0, 29.43) N.
  The smallest slack of an unscaled row is 17.658 N. The contradiction
  control alone changes the first foot's upper normal bound to 4 N,
  retaining its lower bound of 5 N.
* **Independent reference.** [reference_qp.py](../../reference_qp.py) uses
  Clarabel to suggest an active set, solves the equality conditions again,
  and checks the Karush–Kuhn–Tucker residuals against 10⁻⁹. Report the
  largest component error across the horizon and in the first command.
  A reported solution passes the study screen if the relative objective
  distance is at most 10⁻⁶ and the normalized primal violation is at most
  10⁻⁷. Objective comparisons exclude infeasibility directions and every
  deliberately infeasible control.

## The first Newton direction

[The dense code](https://github.com/Simple-Robotics/proxsuite/blob/v0.8.2/include/proxsuite/proxqp/dense/utils.hpp#L271-L324)
and [the sparse code](https://github.com/Simple-Robotics/proxsuite/blob/v0.8.2/include/proxsuite/proxqp/sparse/utils.hpp#L473-L509)
first reject a zero direction. There are no equalities in the condensed tests.
In the remaining cases let z denote the unscaled Newton direction of the
inequality multipliers. The test uses r = ‖Cᵀz‖∞ and b = εₚ ‖z‖∞, together
with a scalar evaluated before dual unscaling. Write s for the scaled direction
and L, U for the scaled bounds. Let s⁺ = max(s,0) and s⁻ = min(s,0). The latter
is signed, as implemented in
[helpers/common.hpp](https://github.com/Simple-Robotics/proxsuite/blob/v0.8.2/include/proxsuite/helpers/common.hpp#L46-L57).
The tested scalar is Uᵀs⁺ − Lᵀs⁻. The implementation declares primal
infeasibility when r ≤ b and this scalar ≤ −b. The support function for the
same finite scaled interval product is Uᵀs⁺ + Lᵀs⁻. A single diagnostic
toggle changes the sign of the second term while preserving the original
test scales, norm, initialization and stopping logic. The sign test is
specific to this path and cannot establish the quality of the final point.

There is a separate check in the original coordinates. For a strictly feasible
witness w with smallest row slack m, box support satisfies

~~~text
support(z) ≥ zᵀCw + m‖z‖₁ ≥ m‖z‖₁ − ‖w‖₁ ‖Cᵀz‖∞.
~~~

With no lower bounds, any negative component of z gives infinite support.
On the original unscaled feasible MPC instances, m = 17.658 and
‖w‖₁ = 117.72 N where N denotes the number of stages. For N ≤ 40 the norm
test at 10⁻⁴ implies support(z) ≥ 17.18712 ‖z‖∞. Thus a negative scalar
at a passing norm test has to be interpreted with the exact bound
representation, sign and scaling used inside the code.

### Why directions can have large components with small Cᵀz

[first_step.py](first_step.py) uses the original data and the observed
equilibration to reconstruct the first direction independently. It selects
every feasible profile with the shipped threshold, including both backends,
the transformed rows and the controls without Ruiz scaling. Use `--full`
to print the details for every selected profile. The default output
includes the baseline details and the largest discrepancy over the grid.

Let Hs, gs, Cs, L and U denote the scaled data. With no equality constraints,
the [initialization](https://github.com/Simple-Robotics/proxsuite/blob/v0.8.2/include/proxsuite/proxqp/dense/helpers.hpp#L201-L267)
solves (Hs + ρI) x₀ = −gs. Form B from the rows of Cs for which Cs x₀
is at or outside a bound. Let b contain those bounds. At zero initial
multipliers the [first step](https://github.com/Simple-Robotics/proxsuite/blob/v0.8.2/include/proxsuite/proxqp/dense/solver.hpp#L756-L871)
obeys the following system, where ρ = 10⁻⁶ and μ = 0.1.

~~~text
(Hs + ρI) Δx + Bᵀs = −Hs x₀ − gs
B (x₀ + Δx) − μs = b
~~~

The check solves this linear system, restores zeros for inactive rows and
compares every component of s with the actual direction before dual
unscaling. The solver tests the full direction even when the line search
rescales the primal update. See the
[dense](https://github.com/Simple-Robotics/proxsuite/blob/v0.8.2/include/proxsuite/proxqp/dense/solver.hpp#L972-L1040)
and [sparse](https://github.com/Simple-Robotics/proxsuite/blob/v0.8.2/include/proxsuite/proxqp/sparse/solver.hpp#L1291-L1368)
evaluation sites.

For a single foot, consider the rows ±fᵧ − 0.6 f_z ≤ 0 and −f_z ≤ −5.
Adding the first two rows and subtracting 1.2 times the third cancels the
coefficient vectors. The right-hand sides combine to 6. If all three upper
bounds are active in this first system, divide each Newton row by its
positive effective row scale Sᵢ (external scaling times Ruiz scaling).
The same combination eliminates every primal variable even after column
scaling. It gives

~~~text
s₊/S₊ + s₋/S₋ − 1.2 sₙ/Sₙ = −6/μ = −60.
~~~

Here + and − index the opposing friction rows, and n indexes the row
enforcing the minimum normal force. The x pair obeys the same identity
when active. Thus the Newton system requires a substantial dual component
in a direction that cancels in the transpose product. Initial activity of
these three rows is compatible with a strictly feasible QP because the
initialization ignores inequalities. The check records the initial force,
active triples, direction discrepancies, row scales, residual in this
identity and the distance to the nearest active-set switch. It excludes
the contradiction controls.

[scalar.py](scalar.py) isolates the mechanism with one primal variable and
finite bounds. The objective is ½·10⁻⁴ x². The rows −3 ≤ x ≤ −1 and
−3 ≤ x ≤ −2 are equivalent to retaining the second row alone. The
optimum is −2 and −2.5 is strictly feasible. The prediction function in [scalar.py](scalar.py) evaluates the first direction and both sign expressions.
The reported checks include absolute solution error, stationarity, primal
violation and complementarity for every scalar run reporting success.

## Raw data and verification

The compressed MPC files contain the exact original matrices, reference
solution, profile, input digest, complete C++ result vectors and all tested
scalar conditions. The first test and each positive test include the full
direction, transposed Jacobian products, lower and upper bounds and Ruiz
scale factors. A zero direction returns before scalar evaluation. The logs
use one-based test order and zero-based inner iteration IDs, so index 1 with
inner index 0 is the first test. Scalar controls use their own small JSON
recordings. Do not combine results from a failed build or partial run with a
complete experiment.

[check.py](check.py) inspects the recorded directions, reconstructs the
actual test, compares residuals with direct matrix products and checks the
strict witness. Changes of the projected support sign are distinguished from
the eventual status after continuing the algorithm. [digest.py](digest.py)
verifies matching numerical inputs across the two releases before grouping
the outcomes. Offline verification of the recorded outputs needs only Python
3.10+ and NumPy. Reproduce the reference solve with the original numerical
stack for full numerical regeneration.

[verify.py](verify.py) allows a portable comparison with the Linux summaries
without modifying the original recorder. Four secondary diagnostic values
per release on Mac differed by up to 5.85 × 10⁻⁹. These values are the
errors of independently recomputed matrix products for the deliberately
contradictory cases after a sign change. The stopping test itself is read
from the recorded C++ trace. With at most six terms per column and a maximum
absolute column sum of 4.4, the difference of two orders of evaluation is
bounded by 2 γ₆ · 4.4 ‖z‖∞, where γ₆ = 6u/(1−6u) with unit roundoff
u = 2⁻⁵³. Only this diagnostic field gets the scale-dependent comparison.
All statuses, decisions and other checks retain the original tolerances.

[audit.py](audit.py) checks the archived source digests and the independent
reference points. It reconstructs active multipliers by least squares from
the recorded primal points and checks positive definiteness, feasibility,
stationarity and complementarity. It verifies each printed table cell against
both backends of each version and checks the stated counts, accuracy
exceptions, direction identities and scalar controls. The compact results
in [output](output) contain the digests, reconstruction details, verification
environment and supporting data for each assertion. Refer to the raw
recordings for complete precision, original inputs and returned vectors.
