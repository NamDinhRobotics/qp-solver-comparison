# Go2 support and posture sensitivity

This supplementary experiment checks whether WBC results survive changes of
posture and support. It uses repeated **cold** calls to the same eleven Python
solvers. Every successive QP is rebuilt for the active contacts. It is a sequence
of static, zero-velocity inverse-dynamics snapshots with contact switches.
There is no forward simulation, impact model, gait tracking or hardware test.
The code does not use warm starts across dimension changes.

## Inputs and reproduction

Use the prospective Python environment with Pinocchio (`pip install pin`).
The model is [Unitree Go2](https://github.com/unitreerobotics/unitree_ros/blob/267182b8521c8d6a631bab1fe63836873237a525/robots/go2_description/urdf/go2_description.urdf)
at revision `267182b8521c8d6a631bab1fe63836873237a525`. Set `GO2_URDF`
to that file, or use the existing robot_descriptions cache under
`~/.cache/robot_descriptions/unitree_ros/robots/go2_description/urdf/`.
A different SHA-256 is rejected. No meshes, proprietary robot software or
automatic downloads are used. Files are generated outside the source data.

From the repository root, use the supplementary launcher for the idle-host
checks. The module can be checked separately in a new directory with:

```sh
python -m unittest supplementary.robot_model_validation.test_protocol
python -m supplementary.robot_model_validation --run 0 --out go2-check --smoke
python -m supplementary.robot_model_validation.analyze go2-check
```

Smoke mode validates execution. Analyze the three completed full sessions with:

```sh
python -m supplementary.robot_model_validation.analyze RUN0/data RUN1/data RUN2/data
```

The analyzer checks hashes, dimensions, input identity, foot placements, full
contact rank, reference KKT residuals, run IDs, completeness, per-call output
scores and transition order. It emits JSON on standard output. It needs NumPy
and the repository only. The caller should also confirm that the external
idle-host decision for each full session was eligible.

## Design

Three controls use the synthetic WBC problem at seed 0 and two Go2 snapshots
with the original uniform 33.5 Nm torque limit. These are separate from the
four additional Go2 series that apply the per-joint URDF effort limits. The
friction coefficient, normal-force bounds, acceleration weights and force
regularization remain 0.6, [5, 250] N, (10 for base and 1 for joints) and
0.0001. The model includes floating-base dynamics, no-slip acceleration
constraints at stance feet, force pyramids and joint torque bounds.

| Series | Thigh and calf angles (rad) | Target base acceleration |
|---|---|---|
| nominal | 0.80, −1.60 | Original Go2 seed-0 target |
| crouched | 1.35, −2.55 | Same as nominal |
| tall | 0.57, −1.14 | (1.5, 0.5, 0, 0, −0.2, 0.1) |
| loaded | 1.05, −2.10 | (5, −2.5, 0.75, 0.2, 0.5, 0) |

The first three components are linear (m/s²), the last three angular (rad/s²).
The loaded case prescribes a stronger acceleration target without adding mass.
The target can differ from the attained acceleration. Nominal and crouched
allow a posture comparison at one fixed command. Tall and loaded jointly vary
posture and command. They are stress cases.

Foot indices 0, 1, 2 and 3 denote FL, FR, RL and RR. Each series follows
`0123 → 013 → 03 → 023 → 0123 → 012 → 12 → 123 → 0123`.
Every transition adds or releases one foot and both diagonal pairs occur.
Released legs flex by (+0.07, −0.14) rad relative to stance, have positive
clearance and are omitted from the contact force and acceleration rows.
Stance frame origins lie on the ground plane. Joint angles are range checked.
Each series includes three all-feet snapshots, so 39 solve slots per sweep
correspond to 31 unique problems including the three controls.

The order of (series, solver) blocks is shuffled in every sweep with seed
64980 + run ID. Each block keeps the prescribed order. There are two warm-up
and 15 measured sweeps. The timer encloses the default qpsolvers.solve_problem
call, including wrapper work and setup. Model construction, copying,
validation, scoring and writing results are outside the timer. For eleven
available solvers this gives 6,435 measured calls per session including 5,280
immediately after a support change. These are repeated calls, not independent
robot trials. No claim of real-time control follows from a sample percentile.

## Interpretation

- `cases.json` contains each QP, its support, frame geometry, joint limits and
  reference primal and dual witnesses. A Clarabel proposal for active rows is
  refined by a separate linear KKT solve. Multipliers are reconstructed and
  primal, stationarity, dual and complementarity residuals must be at most
  1e-8. These are numerical checks in double precision.
- `attempts.jsonl` records the exact order, warm-ups, outcomes, durations,
  solver failures and successful primal vectors. The screen requires normalized
  equality and inequality errors at most 1e-7 and objective distance at most
  1e-6 relative to max(1, abs(reference cost)). Also inspect the componentwise
  force error, contact acceleration and force/torque violations in physical
  units. Those diagnostics are outside the screen. It is an analytical
  sensitivity threshold, not a robot safety criterion.
- `order_complete` excludes incomplete sessions, missing solvers, failed
  warm-ups and any failed measured calls. `order_screened` additionally
  requires every measured solve to pass the external screen. Compare both.
  Each timing summary takes the median within each run and then the median
  of the three run medians. Grouped scores weight solve slots, including
  repeated full-support snapshots. Switch summaries exclude the controls
  and the initial full-support solve in each series. The per-case summaries
  retain the dimension and support effects.
