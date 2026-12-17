"""Evidence-only reports for prospective runs, including incomplete runs.

The historical manuscript emitters remain a replay tool. This reporter has no
hard-coded ranking, speedup or solver-success claims. A parsed artifact alone is
not enough: its producing stage and content hash must agree with the manifest.
"""
import argparse
import csv
import hashlib
import json
import math
from pathlib import Path


ARTIFACTS = {
    'python': 'results.json', 'native': 'cpp_results.json',
    'warmstart': 'warmstart_controlled.json', 'matched': 'matched_tolerance.json',
    'seed': 'seed_study.json', 'urdf': 'wbc_urdf.json', 'gpu': 'gpu_floor.json',
}


def read_json(path):
    def invalid(value):
        raise ValueError('non-finite JSON constant: ' + value)
    return json.loads(path.read_text(), parse_constant=invalid)


def finite(value):
    return isinstance(value, (int, float)) and not isinstance(value, bool) and math.isfinite(value)


def timing_row(source, instance, solver, record):
    """Never promote a failed/mixed/legacy row to a successful timing result."""
    native = source == 'native'
    expected = record.get('n_expected')
    attempted = record.get('n_attempted')
    n_ok = record.get('n_ok')
    n_failed = record.get('n_failed')
    if n_failed is None and isinstance(expected, int) and isinstance(n_ok, int):
        n_failed = expected - n_ok
    warm_failed = record.get('warmup_failed', record.get('warmup_failures', 0))
    count_complete = (type(expected) is int and expected > 0 and
                      attempted == expected and n_ok == expected and n_failed == 0)
    attempts = record.get('attempts', [])
    attempts_valid = all(
        (a.get('ok') is True if native else a.get('status') == 'ok') and
        finite(a.get('ms')) and a['ms'] >= 0 and finite(a.get('objective'))
        for a in attempts)
    eligible = (record.get('status') == 'ok' and count_complete and
                len(attempts) == expected and attempts_valid and warm_failed == 0 and
                finite(record.get('median_ms')) and record['median_ms'] >= 0)
    return {
        'source': source, 'instance': instance, 'solver': solver,
        'status': record.get('status', 'unverified'),
        'n_expected': expected, 'n_attempted': attempted, 'n_ok': n_ok, 'n_failed': n_failed,
        'warmup_failed': warm_failed,
        'complete_valid_attempts': eligible,
        'median_ms': record.get('median_ms') if eligible else None,
        'p99_ms': record.get('p99_ms') if eligible and finite(record.get('p99_ms')) else None,
        'max_rel_ineq_violation': record.get('rel_ineq_violation'),
        'max_rel_eq_violation': record.get('rel_eq_violation'),
        'max_rel_constraint_violation': record.get('rel_violation') if native else None,
        'quality_note': 'solver status and finite output; inspect residuals against the application tolerance',
    }


def produce(work, out):
    work, out = Path(work).resolve(), Path(out).resolve()
    if out == work or work not in out.parents:
        raise ValueError('report output must be a new subdirectory of the run directory')
    manifest = read_json(work / 'run_manifest.json')
    data, issues = {}, []
    for stage, filename in ARTIFACTS.items():
        record = manifest.get('stages', {}).get(stage, {})
        if record.get('state') != 'ok':
            issues.append({'stage': stage, 'reason': record.get('reason', record.get('state', 'not_run'))})
            continue
        path = work / filename
        if not path.is_file():
            issues.append({'stage': stage, 'reason': 'successful stage has no artifact'})
            continue
        digest = hashlib.sha256(path.read_bytes()).hexdigest()
        if digest != record.get('sha256'):
            issues.append({'stage': stage, 'reason': 'artifact differs from manifest hash'})
            continue
        data[stage] = read_json(path)
    rows = []
    for source in ('python', 'urdf'):
        for instance, item in data.get(source, {}).get('instances', {}).items():
            for solver, record in item.get('rows', {}).items():
                rows.append(timing_row(source, instance, solver, record))
    for record in data.get('native', []):
        rows.append(timing_row('native', record['instance'], record['solver'], record))
    # Distinct algorithms: qpOASES configurations count as one solver.
    observed = sorted({r['solver'].split('_')[0] if r['source'] == 'native' else r['solver']
                       for r in rows if r['source'] != 'urdf'})
    summary = {
        'schema': 1, 'kind': 'prospective_report',
        'profile': manifest.get('profile', 'unspecified'),
        'run_state_at_reporting': manifest.get('state'),
        'distinct_solvers_with_records': observed,
        'rows': rows, 'unavailable_artifacts': issues,
        'scope': ('Smoke runs verify execution and accounting only. Their medians and percentiles '
                  'are diagnostics, not evidence for the historical performance ranking. '
                  'No output from this reporter is a historical version reconstruction.'),
    }
    out.mkdir(parents=True, exist_ok=True)
    for name in ('measurement_report.json', 'measurement_report.csv', 'measurement_report.md'):
        if (out / name).exists():
            raise FileExistsError(out / name)
    with (out / 'measurement_report.json').open('x') as f:
        json.dump(summary, f, indent=2, allow_nan=False)
        f.write('\n')
    with (out / 'measurement_report.csv').open('x', newline='') as f:
        keys = list(rows[0]) if rows else ['source', 'instance', 'solver', 'status']
        writer = csv.DictWriter(f, fieldnames=keys)
        writer.writeheader()
        writer.writerows(rows)
    lines = ['# Prospective measurement report', '', summary['scope'], '',
             f"Profile: `{summary['profile']}`. Distinct solver names with records: {len(observed)}.", '',
             'A row contributes a displayed median only when all expected calls and warm-ups '
             'passed the harness checks. Numerical residuals remain separate from this status.', '',
             '| Source | Instance | Solver | Status | Valid / expected | Median (ms) |',
             '|---|---|---|---|---:|---:|']
    def esc(s):
        return str(s).replace('|', '\\|').replace('\n', ' ')
    for r in rows:
        med = f"{r['median_ms']:.6g}" if r['median_ms'] is not None else '—'
        lines.append('| ' + ' | '.join(map(esc, [r['source'], r['instance'], r['solver'], r['status'],
                      f"{r['n_ok']} / {r['n_expected']}", med])) + ' |')
    lines += ['', '## Stage availability', '', '| Stage | State | Reason |', '|---|---|---|']
    for stage, record in manifest.get('stages', {}).items():
        lines.append('| ' + ' | '.join(esc(x) for x in (stage, record.get('state'), record.get('reason', ''))) + ' |')
    if issues:
        lines += ['', '## Unavailable or unverified artifacts', '']
        lines += [f"- {esc(item['stage'])}: {esc(item['reason'])}" for item in issues]
    lines += ['', '## Interpretation', '',
              'Warm-start ratios, accuracy comparisons, GPU microbenchmarks and seed summaries '
              'remain in their raw JSON artifacts. A failed or unavailable stage cannot support '
              'a claim about its result. GPU factorization is not a complete QP solve. '
              'Consensus objectives are numerical cross-checks, not exact certificates.', '']
    (out / 'measurement_report.md').write_text('\n'.join(lines))
    return summary


if __name__ == '__main__':
    ap = argparse.ArgumentParser()
    ap.add_argument('--workdir', required=True, type=Path)
    ap.add_argument('--outdir', required=True, type=Path)
    args = ap.parse_args()
    produce(args.workdir, args.outdir)
