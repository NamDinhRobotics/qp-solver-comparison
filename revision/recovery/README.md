# ProxQP recovery on changing MPC inputs

This follow-up tests whether a retained iterate remains useful when a failed
update costs a second solve. It leaves every [primary replay](../dynamic/README.md)
and its original eligibility decision intact. Neither experiment drives an
actual robot. Recovered actions never feed back into the common trajectories.

## Policy and measurement

Each seed (0–2) covers the force-limit and trot sequences at N = 10, 20, 30
and 40 in condensed and sparse form. The primary trajectory generator,
ProxQP adapter, explicit negative-infinity lower bounds, and stopping rules
are reused. In particular, `eps_primal_inf=1e-9`, `eps_abs=1e-8`, `eps_rel=0`,
`max_iter=100`, and `max_iter_in=300`. Every sequence has a disposable
warm-up on input 0, a fresh start on input 0, then 59 chronological updates.
Case and policy order are shuffled deterministically. Reset recomputes the
equality-constrained guess in a persistent object. Warm retains the previous
result. Neither arm restarts merely because support has changed.

Both arms require a solved status, correctly sized finite x, y and z, and
the primary normalized primal violation at most 1e-7. An exception or any
failed check discards the object and triggers exactly one fresh construction,
initialization and solve on the same input. A recovered object becomes the
next persistent object. If the retry fails, the step remains failed and the
next step starts fresh. The online decision has no access to the reference
solution. Offline, the independent primary score also requires relative
condensed objective distance at most 1e-6. Failing that check cannot cause a
retry or retroactively change the state of either solver.

One wall clock spans preparation, initial setup or update, solve, extraction,
copying the returned vectors, status and primal checks, state changes and
any retry. The logged preparation, API and check intervals lie inside the
group timer. Dispatch and bookkeeping can make their sum smaller than the
total. No retry duration is inferred. A pause of at least 0.5 ms or the
preceding group's elapsed duration, whichever is larger, follows the group
outside the timer. No pause separates the two attempts. Trajectory generation
uses the primary pacing option. Matrix preparation, trajectory generation,
file storage and objective scoring remain outside the group timer. These
times use a different boundary from the API-only primary replay.

## Reproduce and verify

Run from the repository root in the same Linux environment as the primary
replay. Each destination must be new. The smoke check never reads a timer.
The full measurement uses the campaign's CPU 12 and external guard.

```bash
set -eu
python -B -m unittest -v revision.recovery.test_recovery
dest=$(mktemp -d)
python -B -m revision.recovery --run 0 --horizons 10 --smoke --check-only --out "$dest/check"
python -B -m revision.recovery.audit "$dest/check" --partial --out "$dest/check-audit"

export RICO_PACED=1
for run in 0 1 2; do
  python -B -m revision.guard --cpu 12 "$dest/recovery-$run" \
    python -B -m revision.recovery --run "$run"
done
```

The optional `--horizons 10 20` and `--horizons 30 40` split a seed across
separately guarded blocks. Keep each case once. For final analysis, set the
Bash array `primary` to the selected CPU 12 dynamic guard directories covering
all 24 cases. Exclude any pilots. Pass directories containing `accepted.txt`.

```bash
python -B -m revision.recovery.audit "$dest"/recovery-* \
  --primary "${primary[@]}" --out "$dest/audit"
```

The audit checks guard logs and non-overlap, source digests, solver versions,
model and API input hashes, every primary/recovery trajectory array,
reference KKT conditions, all retry and workspace transitions, returned
vectors, timer containment and offline scores. A portable rerun may use
`--portable` to allow local floating-point differences when rebuilding the
model. The two recorded input fingerprints and trajectory arrays must still
match exactly. Use `--partial` for subsets. Subsets never receive qualified
ratios.

## Read the evidence

* Each case retains its reference, trajectory and per-arm JSON and NPZ.
  Vector keys are `index_attempt_variable`, with index −1 for warm-up,
  0 for initial setup and 1–59 for updates. Attempts are 0 and optional 1.
  Failed solver vectors may be certificates. Exceptions produce no vectors.
* `steps.jsonl.gz` contains all decisions, actual component and group
  durations, and independently recomputed scores. `summary.json` separates
  the 96 warm-ups, 96 initial groups and 5,664 updates. Retry counts,
  outcomes, quality failures, strict 30 ms overruns, and calls either late
  or unusable retain every group in their respective denominators.
* For each seed and window, divide the median reset group duration by the
  median warm group duration on identical indices. A ratio above one favors
  warm. The three-seed estimate is the median of these ratios, with the
  observed range. Arm medians in the pooled counts describe individual
  groups. Only `qualified_ratio` supports a performance comparison. It
  requires both arms to pass on the full path, including warm-up, in all
  three seeds and the requested window to occur in every seed. A failed
  first attempt is allowed only if its timed retry passes. The dynamic
  window labels distinguish the nine support switches or command jumps,
  their surrounding steps, and changes to the tight constraint rows.
