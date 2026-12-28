"""Validate stored calls and replay numerical checks without running a solver."""
import json
import math
from pathlib import Path

import numpy as np

from revision.dynamic.audit import checksum, compare, unpack
from revision.dynamic.scoring import PRIMAL_GATE, score
from revision.dynamic.sequence import NSTEP, digest, inspect, model, need

from .protocol import (ARMS, CONFIG, DYNAMIC, FRESH, HORIZONS, PROX, RETAIN,
                       SOLVED, arm_order, case_name, schedule, sources)


def load(path):
    return json.loads(path.read_text())


def verify_block(root):
    meta = load(root/'recovery.json')
    run, hs = meta['run'], meta['horizons']
    timed, smoke = meta['timed'], meta['smoke']
    need(meta['schema'] == 1 and meta['configuration'] == CONFIG and
         meta['source'] == sources(), 'configuration or recorder source drift')
    need(type(run) is int and run in range(3) and hs and hs == sorted(set(hs))
         and set(hs) <= set(HORIZONS), 'seed or horizons')
    need(type(timed) is bool and type(smoke) is bool and not (timed and smoke) and
         meta['steps'] == (9 if smoke else NSTEP) and
         meta['pacing'] == dict(enabled=timed, multiplier=int(timed),
                                minimum_ns=500000 if timed else 0), 'profile or pacing')
    if timed:
        env = meta['versions']
        need(env['platform'] == 'Linux' and env['affinity'] == [12] and meta['blas']
             and all(p['threads'] == 1 for p in meta['blas']), 'Linux/CPU/BLAS')
    expected = [case_name(run, name, n) for name, n in schedule(run, hs)]
    need(list(meta['cases']) == expected, 'wrong case coverage or order')
    for key in expected:
        need(checksum(root/key/'case.json') == meta['cases'][key], 'case manifest changed')
    return meta


def primary_data(path, meta, case, d, references):
    """Require bit-identical deterministic data across independent recordings."""
    p = load(path/'manifest.json')
    need(p['schema'] == 1 and p['scenario'] == case['scenario'] and
         p['N'] == case['N'] and p['run'] == p['seed'] == case['seed'] and
         p['steps'] == meta['steps'] and p['smoke'] == meta['smoke'] and
         p['timed'] == meta['timed'], 'wrong primary replay')
    need(p['versions'] == meta['versions'] and p['configuration']['proxqp'] == PROX and
         p['pacing']['enabled'] == meta['timed'], 'different primary environment')
    need(all(p['source'][Path(f).name] == meta['source'][f] for f in DYNAMIC),
         'primary source disagreement')
    need(p['model_sha256'] == case['model_sha256'] and
         p['sequence_sha256'] == case['sequence_sha256'], 'model or trajectory hash')
    paths = {(f, l): f'{f}_proxqp_{l}.json' for f, l in ARMS}
    for file in ['sequence.npz', 'reference.json', *paths.values()]:
        need(checksum(path/file) == p['files'][file], 'primary file changed ' + file)
    primary = unpack(path/'sequence.npz')
    need(digest(*primary.values()) == case['sequence_sha256'] and
         set(d) == set(primary) and all(np.array_equal(d[k], primary[k]) for k in d),
         'primary array mismatch')
    compare(references, load(path/'reference.json'), 'primary reference', 1.e-10)
    hashes = {}
    for key, name in paths.items():
        arm = load(path/name)
        need((arm['form'], arm['leg']) == key and arm['api'] == 'proxqp',
             'wrong primary arm')
        hashes[key] = arm['input_sha256']
    return hashes


def check_attempt(entry, vectors, m, d, ref, t, form, warm, fresh, timed, portable):
    """Independently reproduce the online decision, then apply the cost screen."""
    need(entry['setup'] is fresh, 'wrong setup or reset')
    ns = entry['ns']
    if timed:
        need(set(ns) == {'prepare', 'api', 'check'} and ns['api'] > 0 and
             all(type(v) is int and v >= 0 for v in ns.values()), 'invalid component time')
    else:
        need(ns is None, 'clocks in check-only data')
    status = entry['status']
    if status is None:
        need(not vectors and isinstance(entry['error'], str) and entry['error'] and
             entry['mode'] is None and entry['iterations'] is None and
             entry['reason'] == 'exception' and entry['primal'] is None, 'invalid exception')
        return None
    need(isinstance(status, str) and status.startswith('PROXQP_') and
         type(entry['iterations']) is int and entry['iterations'] >= 0 and
         entry['error'] is None and entry['mode'] == (RETAIN if warm and not fresh else FRESH),
         'bad solver report or initial guess')
    need(set(vectors) == {'x','y','z'} and
         all(v.dtype == np.float64 for v in vectors.values()), 'missing raw solver vectors')
    x, y, z = (vectors[k] for k in 'xyz')
    full = form == 'sparse'
    sizes = (25*m.N if full else 12*m.N, 13*m.N if full else 0, 24*m.N)
    metrics, violation = None, None
    if status != SOLVED:
        reason = 'status'
    elif any(v.shape != (n,) for v, n in zip((x,y,z), sizes)):
        reason = 'shape'
    elif any(not np.isfinite(v).all() for v in (x,y,z)):
        reason = 'nonfinite'
    else:
        h, b = d['h'][t], d['b'][t]
        gap = m.G @ x[-12*m.N:] - h
        eq = m.sparse_A @ x - b if full else np.zeros(1)
        if np.isfinite(gap).all() and np.isfinite(eq).all():
            violation = max(float(np.max(gap.clip(0))) / max(1., np.linalg.norm(h, np.inf)),
                            float(np.max(np.abs(eq))) / max(1., np.linalg.norm(b, np.inf)))
            reason = 'pass' if violation <= PRIMAL_GATE else 'primal'
            need(math.isclose(violation, entry['primal'], rel_tol=1.e-8, abs_tol=1.e-12),
                 'primal check mismatch')
            if reason == 'pass':
                metrics = score(m, d, ref, t, form, x, z, y)
                need(math.isclose(metrics['relative_primal'], violation, rel_tol=1.e-8,
                                  abs_tol=1.e-12), 'scoring gate mismatch')
        else:
            reason = 'nonfinite'
    need(entry['reason'] == reason and ((violation is None) == (entry['primal'] is None)),
         'online trigger inconsistent with stored vector or status')
    return metrics


def verify_arm(arm, vectors, m, d, refs, timed, portable=False):
    """Audit warm-up, first call, every update, and both attempts if retried."""
    form, leg = arm['form'], arm['leg']
    need(len(arm['steps']) == len(refs), 'lost or duplicated updates')
    known, events = set(), []
    accepted = False
    for index, g in enumerate([arm['warmup'], *arm['steps']], start=-1):
        t = max(0, index)
        ref = refs[t]
        calls = g['attempts']
        need(g['t'] == t and 1 <= len(calls) <= 2 and
             (len(calls) == 2) == (calls[0]['reason'] != 'pass'), 'retry policy violated')
        if timed:
            need(type(g['total_ns']) is int and g['total_ns'] > 0 and
                 sum(sum(c['ns'].values()) for c in calls) <= g['total_ns'],
                 'component times exceed measured group')
        else:
            need(g['total_ns'] is None, 'counter in check-only group')
        for j, c in enumerate(calls):
            fresh = j == 1 or index <= 0 or not accepted
            raw = {}
            for k in 'xyz':
                key = f'{index}_{j}_{k}'
                if key in vectors:
                    raw[k] = vectors[key]
                    known.add(key)
            metrics = check_attempt(c, raw, m, d, ref, t, form, leg == 'warm',
                                    fresh, timed, portable)
        accepted = metrics is not None
        need(g['accepted'] is accepted, 'wrong online decision')
        events.append(dict(scenario=m.name, N=m.N, run=m.seed, form=form, leg=leg,
             index=index, window='warmup' if index < 0 else ref['window'],
             changed=ref['changed'], jump=ref['command_jump'], attempts=calls,
             online=accepted, quality=accepted and metrics['primal_cost_pass'],
             total_ns=g['total_ns'], metrics=metrics))
    need(known == set(vectors), 'unmatched raw vectors')
    return events


def verify_case(folder, meta, primary, portable=False):
    case = load(folder/'case.json')
    s, n, run = case['scenario'], case['N'], case['seed']
    need(run == meta['run'] and folder.name == case_name(run, s, n) and
         list(map(tuple, case['order'])) == arm_order(run, s, n), 'case or arm order')
    files = {f'{form}_{leg}.{ext}' for form, leg in ARMS for ext in ('json','npz')}
    files.update(['sequence.npz', 'reference.json'])
    need(set(case['files']) == files, 'wrong file roster')
    for f in files:
        need(checksum(folder/f) == case['files'][f], 'modified evidence file ' + f)
    m = model(n, s, run)
    exact = m.fingerprint() == case['model_sha256']
    need(exact or portable, 'model fingerprint differs; verify on original stack')
    d = unpack(folder/'sequence.npz')
    need(len(d['q']) == meta['steps'] and digest(*d.values()) == case['sequence_sha256'],
         'wrong trajectory or length')
    refs = inspect(m, d)
    compare(refs, load(folder/'reference.json'), 'reference', 1.e-8 if portable else 1.e-10)
    if not meta['smoke']:
        if s == 'trot':
            need(sum(i['switch'] for i in refs) == 9, 'missing support switch')
        else:
            need(any(i['friction'] and i['upper'] for i in refs) and
                 any(i['changed'] for i in refs), 'inactive stress limits')
    primary_hashes = (primary_data(primary, meta, case, d, load(folder/'reference.json'))
                      if primary is not None else {})
    paired, events = {}, []
    for (form, leg) in ARMS:
        arm = load(folder/f'{form}_{leg}.json')
        need(arm['form'] == form and arm['leg'] == leg, 'mislabeled path')
        sha = arm['input_sha256']
        need(sha == paired.setdefault(form, sha), 'input differs across policies')
        if primary is not None:
            need(sha == primary_hashes[form, leg], 'different primary API inputs')
        if exact:
            xs = ([m.sparse_P, m.sparse_G, d['sparse_q'], d['h'], m.sparse_A, d['b']]
                  if form == 'sparse' else [m.P, m.G, d['q'], d['h']])
            need(digest(*xs, np.full(24*n, -np.inf)) == sha, 'API input hash')
        v = unpack(folder/f'{form}_{leg}.npz')
        events.extend(verify_arm(arm, v, m, d, refs, meta['timed'], portable))
    return dict(case=folder.name, seed=run, scenario=s, N=n,
                model_exact=exact, model_sha256=case['model_sha256'],
                sequence_sha256=case['sequence_sha256'], input_sha256=paired,
                primary_manifest=checksum(primary/'manifest.json') if primary else None,
                recovery_manifest=checksum(folder/'case.json')), events
