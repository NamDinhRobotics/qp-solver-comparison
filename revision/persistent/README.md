# Native OSQP in the standing feedback test

This sensitivity study keeps the [online experiment](../online/README.md)
plant, four disturbance pulses, horizon 40, acceptance test and deadline
policy. It measures three native OSQP paths. A fresh path constructs an
object each tick. Reset updates a persistent object with warm starting
disabled. Retained updates another persistent object with warm starting
enabled. A reset can preserve setup work and an adapted penalty. Each run
rotates the order of the three arms once. The three rotations share one
deterministic scenario. They are not independent random disturbances.

## Execution

Use the revision Linux environment and run from the repository root.
The guard uses CPU 12 for this campaign. Each output path must be new.

```bash
set -eu
dest=$(mktemp -d)
python -B -m revision.persistent --run 0 --check-only --out "$dest/check"
RICO_PERSISTENT_CHECK="$dest/check" python -B -m unittest -v revision.persistent.test_persistent
python -B -m revision.persistent.audit "$dest/check" --functional --out "$dest/check-audit"

export RICO_PACED=1
for run in 0 1 2; do
  python -B -m revision.guard --cpu 12 "$dest/run-$run" \
    python -B -m revision.persistent --run "$run"
done
python -B -m revision.persistent.audit "$dest"/run-* --out "$dest/audit"
```

A functional check collects no application times and generates no
deadline events. Use `--partial` for one or two guarded rotations. A
partial audit or functional check is never marked complete.

## Boundaries and controller

The [dynamic native OSQP options](../dynamic/adapters.py) are checked at
startup. Both tolerances are 1e-8. The iteration cap is 6,000. Termination
checks and adaptive penalty updates use intervals of 25 iterations.
Output is silent. Fresh and retained set `warm_starting=True`, reset
sets it to false. All settings exposed by the native object are recorded.

The fixed sparse Hessian and CSC constraint stack [G; A] are prepared
outside the timer. Each arm has a measured disposable prime and a separate
timed setup on step zero. The timer includes the linear-term copy, current
state RHS, assembly of lower and upper bounds, native setup or update of
q/l/u, solve, status extraction, copying the primal and both dual blocks,
the unchanged online primal gate and copying the first acceptable command.
The native callback enters the [same evaluator](../online/record.py).
After each request the harness rests for at least 2 ms or the elapsed
request duration, whichever is larger. Logging, advancement of the
simulated plant and reference solutions are outside this interval.

Only a solved status with a finite vector and normalized primal violation
at most 1e-7 passes. A time strictly above 30 ms discards the candidate.
A rejected request holds the last applied force, starting with four
vertical 29.43 N forces. The next RHS uses this arm's resulting state.
Invalid and late can coincide. The decision counts separate on-time
invalid, late invalid, late valid and delivered requests.

A finite solved iterate remains eligible for solver reuse even when the
controller held the previous command because of the deadline or primal
gate. A failed status, exception or invalid primal vector clears the
persistent object. The next tick then pays for setup. An offline cost
check cannot affect those decisions. Each episode runs at most 120
transitions and stops on the first attitude component above 0.1 rad in
absolute value. This is a paced simulation with a deadline rule, with no
robot, real-time execution guarantee or comparison to a no-deadline run.

## Evidence

The recorder saves `design.json`, `calls.json`, `paths.json`,
`vectors.npz` and their receipt. The audit verifies source and guard
records, monotonic timing and pauses, request order, solver-state reuse,
the staged primal residuals and each transition by direct force and moment
balance. It uses [online.reference](../online/reference.py) on every
request, including priming, reusing optima only for identical state bytes.
Five sparse KKT residuals must be at most 1e-8. The additional objective
screen uses normalized condensed objective distance at most 1e-6.

`summary.json` separates primes, initial setups and updates. It records
completion and per-arm RMS over the same prefix ending before the earliest
marker across all arms and rotations. It also records completed-episode
RMS separately. Position errors are in millimetres and attitude errors
in degrees. `calls.csv` retains candidate quality, settings identifiers
and previous workspace and guess sources. `exposures.csv` adds applied
force error, command age in steps, and plant error after each transition.
Age is unavailable for the initial hover fallback. `episodes.csv` and
`references.npz` retain individual trajectories' statistics and numerical
references. The audit writes a separate receipt.
