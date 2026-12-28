# Standing feedback with an inscribed friction square

This untimed sensitivity check repeats the 73 imposed schedules of
[the standing experiment](../closed_loop/README.md). Its purpose is to
check whether the delay and loss results persist when every admissible
force also satisfies the circular friction bound.

## Replay

Use the revision Python environment from the repository root. Supply the
original `closed-loop-01` directory with its manifest and three recorded
files. Each output directory must be new.

```sh
python -B -m unittest revision.inner_feedback.test_inner_feedback
python -B -m revision.inner_feedback --base "$DATA/closed-loop-01" --out "$DATA/inner-feedback-01"
python -B -m revision.inner_feedback --base "$DATA/closed-loop-01" \
  --verify "$DATA/inner-feedback-01" --out "$SUMMARY/inner-feedback"
```

The first command runs small analytic tests. Collection rechecks the
original archive, generates one new trajectory per schedule and validates
the saved arrays. Verification repeats the numerical audit from the saved
controls, plans, multipliers and states with no new trajectory solves.
Collection writes `replays.npz`, `summary.json` and `manifest.json`.
Verification writes a recomputed summary and a new manifest referencing
the collection. Both manifests bind the archived baseline and the relevant
source files by SHA-256.

## One changed bound

The baseline uses $|f_x|,|f_y|\leq 0.6 f_z$. The companion uses
$|f_x|,|f_y|\leq (0.6/\sqrt{2}) f_z$. Since $5\leq f_z\leq250$ N,
every point in this smaller square satisfies
$\sqrt{f_x^2+f_y^2}\leq0.6 f_z$. This is conservative along the axes.
The controller still solves a quadratic program with linear inequalities.

On a private controller instance the collector replaces only the
tangential rows and recomputes their two dependent matrices. It checks
the Hessian, bound vectors and every row against a separate stage
construction. It uses the original first-command solver and rollout
unchanged, including the 12 kg model, 30 ms step, horizon of ten,
standing target, external pushes, command buffers, loss schedules,
initial hover and 0.10 rad angle marker. Each trajectory evolves from
its own applied forces. No service times are measured.

## Checks and interpretation

For every new plan the audit propagates predicted states and recovers
costates in reverse order. It checks stationarity, primal bounds, dual
sign and complementarity in the tightened model's original units. A
force and moment balance independently verifies plant transitions,
including the predicted start for compensation. The applied input must
agree with the recorded delivery policy. Every planned and applied force
must satisfy the circular bound. The maximum acceptable residual of
each check is `1e-8`. The audit also checks the first angle crossing and
requires all other trajectories to reach 120 steps.

- `local.radius` contains the immediate, delayed and predicted local
  radii. The free feedback gain is unchanged. The independent Riccati
  recursion and a strictly interior plan at the equilibrium justify
  applying the same derivative to the smaller feasible set.
- `local.periodic` gives the period and per-tick radii for isolated
  losses and both burst policies. It also records closure error and
  minimum slack over an unforced phase-zero periodic orbit, including
  the stored commands when applied. The remaining phases are cyclic
  rotations of the same schedule and have the same nonzero spectrum.
- `common_steps` is the shortest pre-crossing prefix across both groups
  of 73 episodes. RMS errors use the Euclidean position and angle
  differences after each transition. The crossing transition is excluded
  from the shared prefix. `policies.*.common` gives median and range over
  matched phases. `full` includes only pairs where both sides complete
  120 transitions. Differences are inner minus outer for each phase
  before aggregation. Individual exits and times appear in `episodes`.
- `outer_circle_events` lists the baseline transitions where any applied
  foot exceeds the circle by more than `1e-7` N, the same counting
  threshold as [the force audit](../closed_loop/FORCE_CHECK.md).
  Entries give the new signed margin and maximum component change at
  the same zero-based tick if available. These indices match schedules.
  The states may differ after an earlier change. A missing counterpart
  is null. The count of `changed_ticks` also uses `1e-7` N.

This is a comparison of two force approximations in a fixed-geometry
simulation. Circular feasibility alone does not establish contact
stability, actuator feasibility or performance on a robot.
