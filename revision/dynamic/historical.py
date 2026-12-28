"""Recalculate the submitted warm-start ratios from their unrounded operands."""
import argparse
import hashlib
import json
import math
from pathlib import Path


def ratio(num, den, recorded):
    measured = num / den
    if not math.isclose(measured, recorded, abs_tol=0., rel_tol=1.e-12):
        raise ValueError('ratio differs from recorded operands')
    return measured


def reconstruct(root):
    fn = root / 'warmstart_controlled.json'
    digest = hashlib.sha256(fn.read_bytes()).hexdigest()
    checks = (root/'reproducibility'/'HISTORICAL_ARTIFACT_CHECKSUMS.sha256').read_text()
    if [digest, fn.name] not in [line.split() for line in checks.splitlines()]:
        raise ValueError('unrecognized historical archive')
    data = json.loads(fn.read_text())
    rows = []
    for case in data['sweep']:
        p = case['perturbation']
        generic, native, probes = {}, {}, {}
        for solver, record in sorted(case['results'].items()):
            generic[solver] = dict(cold_over_initvals=ratio(
                record['generic_cold_ms'], record['generic_warm_ms'],
                record['generic_speedup']), supplied=int(record['generic_steps_with_guess']))
            native[solver] = dict(cold_over_reset=ratio(
                record['cold_ms'], record['reset_ms'], record['setup_reuse']),
                reset_over_warm=(ratio(record['reset_ms'], record['warm_ms'],
                                       record['warm_start'])
                                 if record.get('warm_leg_available') else None),
                max_relative_objective_difference=record['obj_gap_vs_exact'])
        for interval, probe in case['osqp_check_termination'].items():
            probes[interval] = ratio(probe['reset']['median_ms'], probe['warm']['median_ms'],
                                     probe['warm_start'])
        rows.append(dict(step_percent=100.*p['median_rel_step'], sigma=p['sigma'],
                         generic=generic, native=native, osqp_reset_over_warm=probes))
    ranges = {}
    for name in rows[0]['generic']:
        entries = [row['generic'][name] for row in rows]
        speeds = [e['cold_over_initvals'] for e in entries]
        guesses = [e['supplied'] for e in entries]
        ranges[name] = dict(min=min(speeds), max=max(speeds),
                            supplied_min=min(guesses), supplied_max=max(guesses))
    return dict(source=fn.name, sha256=digest, platform=data['env'],
                N=data['horizon'], steps=data['steps'], reps=data['reps'],
                measured_drift=data['drift_floor'], generic_ranges=ranges, cases=rows)


def main():
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument('--out', type=Path, help='optional new JSON file')
    args = cli.parse_args()
    data = reconstruct(Path(__file__).resolve().parents[2])
    if args.out:
        with args.out.open('x') as f:
            json.dump(data, f, allow_nan=False, indent=2)
            f.write('\n')
    print(json.dumps(data['generic_ranges'], indent=2))
    print('For the central perturbation:', json.dumps(data['cases'][2]['native']))


if __name__ == '__main__':
    main()
