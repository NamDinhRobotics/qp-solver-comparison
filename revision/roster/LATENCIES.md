# Per-path cold latencies

Run from the repository root in the [roster environment](README.md). The input is the directory produced by a full [three-seed audit](audit.py). A preflight, a partial audit and the individual guard directories cannot supply these results. Use a new output directory outside the audit directory.

~~~bash
python -B -m revision.roster.latencies "$work/roster" --out "$work/latencies"
python -B -m unittest revision.roster.test_latencies
~~~

The exporter verifies `SHA256SUMS`, checks the complete schedule and status rules, reconstructs each eligibility decision from the stored screen values, then recomputes the cell medians and reconciles them with `cells.json` and `summary.json`. It does not invoke a solver or measure time. The preceding audit supplies the numerical checks against the archived vectors and independent reference.

- `roster-latencies.csv` has 513 rows covering 27 solver/input paths at 19 horizons. Each row partitions 15 measured calls and six warm-ups into mutually exclusive outcomes. The three seed columns retain medians only for eligible seeds. The median, minimum and maximum over seeds are blank unless all three qualify.
- `roster-latencies.tex` is an includable LaTeX table with label `tab:roster-latencies`. It requires `booktabs` and displays all 27 paths at horizons 10, 14, 20 and 40. The Cells column counts eligible horizon/seed combinations out of 57 for the path across the entire horizon grid. Forms without a scheduled implementation have no row.

## Eligibility

Each seed needs two successful warm-ups and five successful measured calls. Every solution must pass the common primal and objective screens. A seed median uses its five measured calls. A reported path time in milliseconds is the median of those three seed medians. These times describe the [Python call boundary](record.py). Compute paired form ratios within each seed before aggregation, as in [the original audit](audit.py). Dividing two displayed times can yield a different ratio.

| Code | Count suffix | Meaning |
|---|---|---|
| U | `unsupported` | Explicit rejection of the input form |
| F | `failed` | Other exception or unsuccessful status, even if a vector was exposed |
| V | `unscored` | Success reported, but the primal vector is absent, nonfinite or incorrectly sized |
| Q | `screen_failed` | Successful finite return failing the numerical screen |
| OK | `qualified` | Successful finite return passing both checks |

A call takes the first matching category in the table. The row status joins distinct rejection codes with `+` when needed. A single rejection, even during warm-up, suppresses the path time for that horizon. The count columns use the prefixes `measured_` and `warmup_`. The time columns are never filled with failure durations.
