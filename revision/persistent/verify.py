"""Independently audit OSQP histories, timers, external quality and transitions."""
import numpy as np
from revision.online.audit import FIXED, online_gate, walk
from revision.online.record import N, STEPS, sha, need
from .record import ARMS, CONFIG, STATIC, sources


def design(info):
    run = info['run']
    need(type(run) is int and run in range(3) and type(info['timed']) is bool, 'run or mode')
    order = ARMS[run:] + ARMS[:run]
    common = dict(verbose=False, eps_abs=1.e-8, eps_rel=1.e-8, check_termination=25,
                  adaptive_rho_interval=25, max_iter=6000)
    expected = dict(schema=1, N=40, steps=120, dt=.03, angle_limit_rad=.10,
                    primal_limit=1.e-7, budget_ns=30_000_000, order=list(order),
                    pulses=[[12,14.,0.], [43,0.,-15.], [76,-10.,12.], [100,11.,9.]],
                    settings={a: dict(common, warm_starting=a!='reset') for a in ARMS},
                    source=sources(), stack=STATIC)
    need(all(info[k]==v for k,v in expected.items()), 'protocol or source drift')
    need(len(info['osqp_interface_sha256'])==64, 'missing OSQP implementation hash')
    if info['timed']:
        env = info['environment']
        need(env['platform']=='Linux' and env['affinity']==[12] and info['blas'] and
             all(p['threads']==1 for p in info['blas']), 'wrong platform, CPU or BLAS')
        need(info['min_rest_ns']==2_000_000 and
             0 < info['started_unix_ns'] < info['ended_unix_ns'], 'wall interval or pacing')
    else:
        need(all(info[k] is None for k in ('started_unix_ns','ended_unix_ns','min_rest_ns')),
             'timed fields in a functional run')
    return order


def timers(info, calls):
    fields = ('start_ns','end_ns','ns','rest_ns','after_rest_ns')
    previous = None
    for i, c in enumerate(calls):
        need(c['id'] == i, 'incorrect call index')
        if not info['timed']:
            need(c['late'] is None and all(c[k] is None for k in fields), 'functional clock')
            continue
        need(all(type(c[k]) is int for k in fields), 'missing timestamp')
        ns = c['end_ns']-c['start_ns']
        need(ns>0 and ns==c['ns'] and c['late'] is (ns>30_000_000), 'duration or deadline')
        need(c['rest_ns']==max(ns,2_000_000) and
             c['after_rest_ns']-c['end_ns']>=c['rest_ns'], 'insufficient pacing')
        need(previous is None or c['start_ns']>=previous, 'overlapping request or pause')
        previous = c['after_rest_ns']
    if info['timed']:
        need(previous-calls[0]['start_ns'] <=
             info['ended_unix_ns']-info['started_unix_ns']+1_000_000,
             'monotonic timestamps outside wall interval')


def reason(c):
    if c['t'] < 0:
        return 'prime'
    if not c['passed']:
        return 'invalid_late' if c['late'] else 'invalid'
    return 'valid_late' if c['late'] else 'delivered'


def verify(info, calls, paths, arrays, model):
    order = design(info)
    need(set(paths)==set(order) and all(0<len(paths[a])<=STEPS for a in order), 'missing path')
    expected = [(a,-1,[]) for a in order]
    expected += [(a,t,['deadline']) for t in range(STEPS) for a in order if t<len(paths[a])]
    need([(r['arm'],r['t'],r['recipients']) for r in calls]==expected, 'wrong call order')
    timers(info, calls)
    model.check_fixed(arrays)
    paired = FIXED.copy()
    checked, previous = [], {}
    for row in calls:
        arm, i, t = row['arm'], row['id'], row['t']
        prior = previous.get(arm)
        src = prior['id'] if (t>0 and arm!='fresh' and prior['found'] and
                              prior['finite_primal']) else None
        guess = src if arm=='retained' else None
        need(row['setup'] is (src is None) and row['workspace_from']==src and
             row['guess_from']==guess, 'incorrect OSQP state reuse')
        if t>=0:
            previous[arm] = row
        options = row['settings']
        if options is not None:
            need(all(options[k]==v for k,v in CONFIG[arm].items()), 'effective OSQP setting')
        if row['error'] is None:
            need(options is not None and type(row['iterations']) is int and
                 0<=row['iterations']<=6000 and type(row['rho_updates']) is int and
                 row['rho_updates']>=0, 'invalid iteration or setting record')
        names = {k:f'{i}_{k}' for k in ('state','q','b','x','y','z')}
        data = {k: arrays[name] for k,name in names.items() if name in arrays}
        paired.update(names[k] for k in data)
        need(('y' in data)==('z' in data), 'partial native dual')
        if 'y' in data:
            need(data['y'].shape==(13*N,) and data['z'].shape==(24*N,), 'split dual dimensions')
        # This check reconstructs each sparse stage in physical coordinates.
        passed = online_gate(model, row, data)
        optimum = model.optimum(data['state'])
        quality = model.candidate(optimum, data)
        checked.append(dict(**row, **quality, run=info['run'], decision=reason(row),
                            workspace_origin=reason(prior) if src is not None else None,
                            guess_origin=reason(prior) if guess is not None else None,
                            screened=passed and quality['cost_pass']))
    need(set(arrays)==paired, 'orphaned raw vector')
    refs = list(model.cache.values())
    tracks = {}
    for arm in order:
        # walk uses moment/force balance and the independent push schedule.
        rows = walk('deadline', arm, paths[arm], checked, arrays, refs)
        for original,r in zip(paths[arm],rows):
            need(original['age']==r['age'] and original['initial_hover']==r['initial_hover']
                 and r['delivered']==(r['decision']=='delivered'), 'age or hold mismatch')
        tracks[arm] = rows
    return checked, tracks
