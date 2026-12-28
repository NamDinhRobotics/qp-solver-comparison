# Applied forces in the standing experiments

Run from the repository root with the revision dependencies. Supply a new JSON
path in an existing directory. The command reads the archived controls and
creates the report exclusively.

```sh
python -B -m unittest revision.closed_loop.test_force_check
python -B -m revision.closed_loop.force_check --data /path/to/ubuntu/data --out NEW.json
```

The input selection comes from [campaign.json](../campaign.json) through
`revision.provenance.plan()`. A complete report requires all 73 imposed
episodes, the three fresh runs with six paths per run, and the three native
OSQP runs with three paths per run. Use `--partial` during transfer to skip
absent recording directories. The partial flag always sets `eligible` to
false. Present recordings must pass validation even in partial mode.

## Counting convention

The unit is one **applied** 12-component control per policy transition,
including the transition that first crosses the small-angle diagnostic.
The imposed schedules use the saved delivered input for each tick. For
the measured paths the check recovers the first force block from the
returned sparse primal when accepted, or the previous applied force on a
hold. Until the first acceptance, a hold applies equal weight support.
Rejected candidates and priming calls contribute no applied forces.
Fresh paths can share a solver request but each path has its own simulated
plant. A common command therefore counts once per policy, including before
divergence. No inference of independence between these ticks is intended.

For each foot the signed residual in newtons is
`hypot(fx,fy) - 0.6*fz`. We count a tick when any foot has residual strictly
greater than `1e-6 N`, the same absolute allowance used for the paired 16-gon test. A second count uses
`2.5e-5 N`, the largest raw inequality tolerance in the measured gate
(`1e-7 * 250 N`). The simulated controller tests the square approximation,
so the circle diagnostic cannot affect its trajectory. The square check
includes both signed tangential limits and the normal range of 5 to 250 N.
We require positive vertical forces, finite entries and square feasibility
within the existing bounds of `1e-8 N` for imposed trajectories or
`2.5e-5 N` for measured paths, with a `1e-10 N` comparison allowance.

## Verification and report

The imposed verifier checks source and data hashes, the KKT conditions,
delivery rules and transitions. For measured records the diagnostic checks
the accepted guards, recorder hashes, receipt, fixed plant and sparse
matrices, call sequence, elapsed times, gate decisions, shared requests,
first-block or hold selection and force-balance transitions. This pass
does not time or solve QPs. Run the online and persistent audits separately
for optimality, workspace reuse and their numerical summaries.

The report keeps `studies.closed`, `studies.online` and `studies.persistent`
separate. Each contains `totals`, `groups` and `episodes`. Groups identify
the imposed schedule or the measured arm and delivery policy.

- `ticks`, `outside_ticks` and `affected_episodes` count applied commands,
  commands exceeding the circular allowance and episodes containing one.
- `foot_ticks` counts four feet per transition. `outside_foot_ticks` counts
  all exceedances, including several feet on the same tick.
- `outside_at_gate_ticks` uses the second absolute allowance on the circle.
  `square_outside_ticks` uses the first allowance on the modeled bounds.
- `min_circle_margin_N` is the smallest signed margin, positive inside.
  `max_circle_excess_N` and `max_square_excess_N` are clipped below at zero.
  `max_utilization` is the maximum tangential norm divided by `0.6*fz`.
- `origins` and `outside_origins` distinguish new, delayed, held, advanced
  and initial hover commands. A burst episode can exceed the circle on a
  newly accepted input after the burst. Episode `events` give zero-based
  ticks and foot indices in the stored four-foot order.

These are diagnostics of the specified 12 kg fixed-geometry model.
An excess identifies a force outside the assumed circular cone. Passing
this check alone establishes neither actual contact nor robot stability.
