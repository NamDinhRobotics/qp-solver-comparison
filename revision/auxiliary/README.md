# qpOASES auxiliary working sets

This offline diagnostic follows one cold `init` per configuration. At each of two horizons (10 and 40) it crosses `initialStatusBounds` (bit 7) and `enableRamping` (bit 0) on both backgrounds of the remaining eight settings. The masks are 0, 1, 128, 129, 894, 895, 1022 and 1023. A set bit selects the MPC preset. No clock or CPU time limit is supplied. Use the original ablation for latency.

Run in Bash at the repository root using the [Linux environment](../BUILD_NATIVE.md). Set `ABLATE` to the complete accepted ablation directory containing `accepted.txt`. Use fresh output directories and keep the trace folder for audit.

~~~bash
work=$(mktemp -d "$HOME/qp-observe.XXXXXXXX")
bash revision/auxiliary/build.sh "$work/build"
python -B -m revision.auxiliary --build "$work/build" --ablate "$ABLATE" --out "$work/traces"
~~~

The builder extracts the [pinned qpOASES commit](https://github.com/coin-or/qpOASES/tree/2a576ab7f5761918b66b726f55097855b73ee54b) from `$CPP_ROOT/src/qpOASES` by `git archive`. Only the new private `QProblem.cpp` receives observation calls. [build.py](build.py) checks source SHA-256 values and extracts the original option setters from [solvers.cpp](../native/solvers.cpp). The build manifest records compiler settings and digests of sources, patched code, library and executable. No source checkout, installed library or recorded input is modified.

To verify saved traces without a compiler or executing the instrumented solver, set `TRACES` to the directory with `manifest.json` and 16 text files. In a fresh shell, also set `work` to an existing writable directory and `ABLATE` as above.

~~~bash
python -B -m revision.auxiliary --verify "$TRACES" --ablate "$ABLATE" --out "$work/recheck"
~~~

The [auditor](__main__.py) checks the original guard and every archived ablation input. It uses the saved condensed matrices, with no explicit variable bounds and upper inequalities `Gx <= h`. It compares each exit code, nWSR and primal vector with three measured repetitions. It checks final row identities, feasibility, objective and primal/dual conditions against an independently polished [reference](../../reference_qp.py). See `summary.json` for all 16 rows.

- `before` and `after` bracket optional initial ramping, after the auxiliary working set is established. `nFX` counts fixed variables and `nAC` counts active general rows. `bounded` counts internal `ST_BOUNDED` classifications. Auxiliary bound statuses do not imply physical box constraints.
- Each `step` records the iteration, local blocking index, variable-bound flag, requested status (−1 lower, 0 remove, 1 upper, 2 undefined), `tau <= EPS` flag and zero or more triples of global index, previous status and new status. Variable indices precede general rows. The replay checks all changes against the terminal statuses.
- Additions and removals count observed status changes per completed `changeActiveSet` call. A side switch counts as one removal and one addition. Transient edits within a call are invisible. `reramps` counts additional `performRamping` calls during the solve. These two fixed inputs can establish the observed working-set path. They cannot assign elapsed time to individual operations or establish behavior on other QPs.
