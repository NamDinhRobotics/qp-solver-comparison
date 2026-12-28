"""Compute or audit a deterministic SRBD experiment without measuring any clocks."""
import argparse
import csv
import hashlib
import json
from pathlib import Path
import platform
from statistics import median

import numpy as np
import scipy

from .audit import (TOL, independent_model, local_analysis, metrics, need, validate,
                    expected_push)
from .model import (ANGLE_LIMIT, ARM, DT, HORIZON, MPC, PHASES, PULSES, STEPS,
                    force_series, rollout)

KEYS = ('state', 'start', 'plan', 'multiplier', 'command', 'planned_losses')


def cases():
    for kind, count in PHASES.items():
        for phase in range(count):
            yield kind, phase, f'{kind}_{phase:02d}'


def sha(path):
    with path.open('rb') as f:
        return hashlib.file_digest(f, 'sha256').hexdigest()


def source_hashes():
    here = Path(__file__).resolve().parent
    paths = [here/name for name in ['__main__.py', 'model.py', 'audit.py']]
    paths.extend(here.parents[1]/name for name in ['problems.py', 'warmstart_controlled.py'])
    return {path.name: sha(path) for path in paths}


def calculate(controller):
    payload = {'forces_N': force_series()}
    for kind, phase, key in cases():
        arrays = rollout(controller, kind, phase)
        payload.update({key+'_'+v: arrays[v] for v in KEYS})
    return payload


def stats(values):
    return dict(median=median(values), minimum=min(values), maximum=max(values))


def process(controller, archive):
    A, B = independent_model()
    local = local_analysis(A, B, controller)
    names = {key+'_'+v for _, _, key in cases() for v in KEYS} | {'forces_N'}
    need(set(archive) == names, 'incomplete array set')
    impulses = archive['forces_N']
    need(np.array_equal(impulses, [expected_push(t) for t in range(STEPS)]),
         'unexpected forces')
    replays = []
    checks = []
    common = STEPS
    for kind, phase, key in cases():
        d = {v: archive[key+'_'+v] for v in KEYS}
        c = validate(kind, phase, d, A, B)
        n = len(d['command'])
        hit = float(np.max(np.abs(d['state'][-1, :3]))) > ANGLE_LIMIT
        if hit:
            common = min(common, n-1)
        replays.append((kind, phase, d, hit, n))
        checks.append(c)
    need(common > 0, 'no comparable samples before departure')
    rows = []
    for kind, phase, d, hit, n in replays:
        partial = metrics(d, common)
        observed = metrics(d, n)
        rows.append(dict(policy=kind, phase=phase, completed=not hit,
                         first_exit_step=n if hit else None, **observed,
                         **{'common_'+k: v for k, v in partial.items()}))
    keys = list(observed)
    summary = {}
    for kind in PHASES:
        all_rows = [r for r in rows if r['policy'] == kind]
        complete = [r for r in all_rows if r['completed']]
        summary[kind] = dict(
            episodes=len(all_rows), complete=len(complete),
            exits=[r['first_exit_step'] for r in all_rows if not r['completed']],
            common={k: stats([r['common_'+k] for r in all_rows]) for k in keys},
            full={k: stats([r[k] for r in complete]) for k in keys} if complete else None)
    paired = {}
    a = [r for r in rows if r['policy'] == 'burst']
    b = [r for r in rows if r['policy'] == 'buffer']
    need([r['phase'] for r in a] == [r['phase'] for r in b], 'unpaired phases')
    for key in ('rms_position_mm', 'rms_attitude_deg', 'tracking_cost', 'total_cost'):
        delta = [y[key]-x[key] for x, y in zip(a, b) if x['completed'] and y['completed']]
        if delta:
            paired[key] = dict(n=len(delta), **stats(delta))
    result = dict(
        scope='fixed-geometry simulation with imposed schedules, no timing data',
        N=HORIZON, periods=STEPS, dt_s=DT, attitude_marker_rad=ANGLE_LIMIT,
        disturbances=[dict(start_step_zero_based=i, steps=4, force_N=[fx,fy,0.])
                      for i,fx,fy in PULSES],
        lever_arm_m=ARM.tolist(), peak_external_N=float(np.linalg.norm(impulses,axis=1).max()),
        cases=len(rows), plans_checked=sum(r['steps'] for r in rows),
        common_steps=common, KKT_and_replay_tolerance=TOL,
        max_residuals={k:max(c[k] for c in checks) for k in checks[0]},
        local=local, policies=summary, paired_buffer_minus_burst=paired)
    return result, rows


def dump_json(path, data):
    with path.open('x') as f:
        json.dump(data, f, allow_nan=False, indent=2)
        f.write('\n')


def check_same(old, new):
    if isinstance(new, dict):
        need(set(old) == set(new), 'changed keys')
        for key in new:
            check_same(old[key], new[key])
    elif isinstance(new, list):
        need(len(old) == len(new), 'length mismatch')
        for x, y in zip(old, new):
            check_same(x, y)
    elif isinstance(new, float):
        need(np.isclose(old, new, rtol=1.e-9, atol=1.e-9), f'mismatch {old} and {new}')
    else:
        need(old == new, f'mismatch {old} and {new}')


def verify(root):
    with (root/'manifest.json').open() as f:
        manifest = json.load(f)
    need(manifest['source'] == source_hashes(), 'different implementation')
    need(set(manifest['files']) == {'replays.npz','summary.json','episodes.csv'},
         'unexpected file set')
    for fn, value in manifest['files'].items():
        need(sha(root/fn) == value, 'hash mismatch: ' + fn)
    with np.load(root/'replays.npz', allow_pickle=False) as archive:
        summary, rows = process(MPC(), archive)
    check_same(json.loads((root/'summary.json').read_text()), summary)
    with (root/'episodes.csv').open() as f:
        csv_rows = list(csv.DictReader(f))
    need(len(rows) == len(csv_rows), 'row count mismatch')
    for record, raw in zip(rows, csv_rows):
        need(set(record) == set(raw), 'column mismatch')
        for k,v in record.items():
            if isinstance(v, float):
                check_same(float(raw[k]), v)
            else:
                need(raw[k] == ('' if v is None else str(v)), 'episode value mismatch')
    return summary


def record(out):
    out.mkdir(parents=True, exist_ok=False)
    controller = MPC()
    arrays = calculate(controller)
    summary, rows = process(controller, arrays)
    with (out/'replays.npz').open('xb') as f:
        np.savez_compressed(f, **arrays)
    dump_json(out/'summary.json', summary)
    with (out/'episodes.csv').open('x', newline='') as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    metadata = dict(schema=1, software=dict(python=platform.python_version(),
                    numpy=np.__version__, scipy=scipy.__version__, platform=platform.system()),
                    source=source_hashes(),
                    files={name:sha(out/name) for name in ['replays.npz','episodes.csv',
                                                          'summary.json']})
    dump_json(out/'manifest.json', metadata)
    return verify(out)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    operation = parser.add_mutually_exclusive_group(required=True)
    operation.add_argument('--out', type=Path, help='create new evidence directory')
    operation.add_argument('--verify', type=Path, help='recheck an existing recording')
    args = parser.parse_args()
    d = record(args.out) if args.out else verify(args.verify)
    print('Verified episodes and QPs', d['cases'], d['plans_checked'])
    print('Local spectral radii', d['local']['radius'])
    print('Maximum residuals', d['max_residuals'])
    for policy, row in d['policies'].items():
        print(policy, row['complete'], 'of', row['episodes'], 'exits', row['exits'],
              'full RMS position in mm', row['full']['rms_position_mm'] if row['full'] else None)


if __name__ == '__main__':
    main()
