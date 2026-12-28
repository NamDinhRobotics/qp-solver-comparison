"""Replay-independent checks. Reads recorded data without importing a QP solver."""
import csv
import hashlib
import json
import math
from pathlib import Path

import numpy as np

from .scoring import OBJECTIVE_GATE, PRIMAL_GATE, score
from .sequence import (ACTIVE_TOL, DT, HALF_CYCLE, NOISE, NSTEP, REF_TOL,
                       SETTINGS, digest, inspect, model, need)

APIS = ('daqp', 'osqp', 'osqp_generic', 'proxqp')
FORMS = ('condensed', 'sparse')
CORE = ('problems.py', 'warmstart_controlled.py', 'adapters.py', 'scoring.py',
        'sequence.py', '__main__.py')


def expected_legs(scenario, api):
    if api == 'osqp_generic':
        return ('cold', 'guess')
    return ('cold', 'reset', 'warm') + (('restart',) if scenario == 'trot' else ())


def checksum(path):
    with path.open('rb') as f:
        return hashlib.file_digest(f, 'sha256').hexdigest()


def unpack(path):
    with np.load(path, allow_pickle=False) as z:
        return {k: z[k] for k in z.files}


def compare(a, b, section, tol=1.e-9):
    if isinstance(a, list):
        need(len(a) == len(b), f'{section}: list length')
        for i, (x, y) in enumerate(zip(a, b)):
            compare(x, y, f'{section}/{i}', tol)
    elif isinstance(a, dict):
        need(set(a) == set(b), f'{section}: keys')
        for k in a:
            compare(a[k], b[k], f'{section}/{k}', tol)
    elif isinstance(a, (float, np.floating)):
        need(math.isclose(a, b, rel_tol=1.e-9, abs_tol=tol),
             f'{section}: {a} != {b}')
    else:
        need(a == b, f'{section}: {a} != {b}')


def check_status(row, api, timed):
    need((timed and type(row['ns']) is int and row['ns'] > 0) or
         (not timed and row['ns'] is None), 'invalid timer')
    need(type(row['success']) is bool, 'invalid success flag')
    status = row['status']
    tag = {'osqp': 'solved', 'osqp_generic': 'solved',
           'proxqp': 'PROXQP_SOLVED', 'daqp': '1'}[api]
    need(status == 'exception' or row['declared'] == (status == tag),
         'inconsistent solver status')
    need(row['success'] == (status == tag and not row['error']), 'success mismatch')
    if row['success'] and api == 'daqp':
        need(row['api_flag'] >= 0, 'DAQP setup or update failed')


def guard_record(root, manifest):
    """Check an enclosing guard, if present. Loose exports are marked unverified."""
    directory = Path(root).resolve()
    for base in (directory.parent, directory.parent.parent):
        path = base/'decision.json'
        if not path.is_file() or not (base/'load.csv').is_file():
            continue
        decision = json.loads(path.read_text())
        need(decision['exit_code'] == 0 and decision['state'] == 'eligible',
             'excluded timing block')
        need(manifest['timed'] and manifest['versions']['affinity'] == [decision['cpu']],
             'guard and replay affinity differ')
        if (base.parent/'accepted.txt').is_file():
            need((base.parent/'accepted.txt').read_text().strip() == base.name,
                 'not the selected attempt')
        for name in CORE[2:]:
            need(decision['source']['revision/dynamic/' + name] == manifest['source'][name],
                 'source changed after guard started')
        with (base/'load.csv').open() as f:
            samples = list(csv.DictReader(f))
        split = next((i for i, row in enumerate(samples) if row['phase'] == 'measure'), -1)
        need(split >= 24, 'inadequate idle period')
        for i in range(split-24, len(samples)):
            row = samples[i]
            total, own, sibling = [float(row[k]) for k in
                                   ('cores_busy', 'cpu_busy', 'sibling_busy')]
            temp = int(row['temp_mC'])
            need(int(row['ac']) == 1 and 0 < temp < 90000 and
                 int(row['throttle_ms']) == 0 and int(row['external_gpu']) == 0,
                 'power or thermal guard failed')
            if i < split:
                need(row['phase'] == 'wait' and int(row['quiet']) == 1 and
                     temp < 80000 and total < .8 and own < .12 and sibling < .12,
                     'idle period interrupted')
            else:
                need(row['phase'] == 'measure' and int(row['valid']) == 1 and
                     total - own < 1. and sibling < .25, 'contaminated timing')
        return dict(verified=True, governor=decision['governor'],
                    observations=len(samples)-split, log_sha256=checksum(base/'load.csv'),
                    decision_sha256=checksum(path))
    return dict(verified=False)


def verify(root, portable=False):
    root = Path(root)
    m = json.loads((root/'manifest.json').read_text())
    run, scenario, N, steps, timed = (m[k] for k in ('run', 'scenario', 'N',
                                                     'steps', 'timed'))
    need(m['schema'] == 1 and m['seed'] == run and run in range(3) and
         scenario in SETTINGS and N in (10, 20, 30, 40), 'invalid manifest')
    need(steps == (9 if m['smoke'] else NSTEP), 'wrong number of steps')
    paced = m['pacing']['enabled']
    need(type(paced) is bool and (timed or not paced) and
         m['pacing'] == dict(enabled=paced, min_ns=500000 if paced else 0,
                             preceding_duration_multiplier=1 if paced else 0,
                             applied_after_reference_steps=paced),
         'inconsistent pacing policy')
    if timed:
        need(m['versions']['platform'] == 'Linux' and
             len(m['versions']['affinity']) == 1 and
             all(pool['threads'] == 1 for pool in m['blas']), 'not pinned')
    c = m['configuration']
    need([c[k] for k in ('dt', 'half_cycle', 'sigma', 'bounds', 'active_N',
                         'objective_gate', 'primal_gate', 'reference_KKT_gate')] ==
         [DT, HALF_CYCLE, NOISE, list(SETTINGS[scenario]), ACTIVE_TOL, OBJECTIVE_GATE,
          PRIMAL_GATE, REF_TOL], 'incompatible gates or trajectory')
    need(c['proxqp']['eps_primal_inf'] == 1.e-9 and c['proxqp']['eps_abs'] == 1.e-8
         and c['osqp']['eps_abs'] == c['osqp']['eps_rel'] == 1.e-8,
         'unexpected solver settings')
    expected = {(form, api, leg) for form in FORMS for api in APIS
                for leg in expected_legs(scenario, api)}
    need(set(map(tuple, m['policy_order'])) == expected and
         len(m['policy_order']) == len(expected), 'incomplete path roster')
    files = {'_'.join(key) + ext for key in expected for ext in ['.json', '.npz']}
    files.update({'reference.json', 'sequence.npz'})
    need(set(m['files']) == files, 'incomplete list of evidence files')
    for fn in files:
        need(checksum(root/fn) == m['files'][fn], f'file mismatch {fn}')
    here = Path(__file__).parent
    for fn in CORE:
        path = (here.parents[1] if fn in CORE[:2] else here)/fn
        need(checksum(path) == m['source'][fn], f'different measurement source {fn}')
    scenario_data = model(N, scenario, run)
    model_exact = scenario_data.fingerprint() == m['model_sha256']
    need(portable or model_exact, 'model digest differs; verify on measurement stack')
    d = unpack(root/'sequence.npz')
    need(digest(*d.values()) == m['sequence_sha256'], 'sequence hash mismatch')
    refs = json.loads((root/'reference.json').read_text())
    need(len(refs) == len(d['q']) == steps, 'wrong sequence length')
    rebuilt = inspect(scenario_data, d)
    compare(rebuilt, refs, 'reference', 1.e-8 if portable else 1.e-10)
    paths = {}
    arm_hashes = {}
    for form, api, leg in sorted(expected):
        stem = f'{form}_{api}_{leg}'
        entry = json.loads((root/(stem+'.json')).read_text())
        need((form, api, leg) == (entry['form'], entry['api'], entry['leg']),
             'swapped path labels')
        sha = entry['input_sha256']
        need(sha == arm_hashes.setdefault((form, api), sha), 'unpaired API inputs')
        rec = entry['attempts']
        need(len(rec) == steps, 'missing attempts')
        check_status(entry['warmup'], api, timed)
        v = unpack(root/(stem+'.npz'))
        need(set(v) == {'x', 'y', 'z'} and all(len(a) == steps for a in v.values()),
             'missing vectors')
        if any(a['success'] for a in rec):
            settings = entry['settings']
            if api.startswith('osqp') or api == 'proxqp':
                base = c['osqp' if api.startswith('osqp') else 'proxqp']
                need(all(settings[k] == value for k, value in base.items()),
                     'API settings differ')
            if api == 'osqp':
                need(settings['warm_starting'] == (leg != 'reset'), 'wrong OSQP mode')
        for t, row in enumerate(rec):
            need(row['t'] == t, 'unpaired step')
            check_status(row, api, timed)
            fresh = (api == 'osqp_generic' or leg == 'cold' or t == 0 or
                     not rec[t-1]['success'] or (leg == 'restart' and refs[t]['switch']))
            need(fresh == row['setup'], 'unexpected workspace reset')
            guess = leg == 'guess' and t > 0 and rec[t-1]['success']
            need(row['supplied_guess'] == guess, 'wrong generic initial value policy')
            if row['success']:
                if api == 'proxqp':
                    expected_mode = ('WARM_START_WITH_PREVIOUS_RESULT'
                                     if not fresh and leg in ('warm', 'restart')
                                     else 'EQUALITY_CONSTRAINED_INITIAL_GUESS')
                    need(row['initial_guess'] == expected_mode, 'wrong ProxQP mode')
                metrics = score(scenario_data, d, refs[t], t, form,
                                v['x'][t], v['z'][t], v['y'][t])
                compare(metrics, row['metrics'], f'{stem}/{t}', 1.e-8 if portable else 1.e-10)
            else:
                need('metrics' not in row and all(np.isnan(a[t]).all() for a in v.values()),
                     'attempt to score a failed call')
        paths[form, api, leg] = entry
    return m, refs, paths, model_exact
