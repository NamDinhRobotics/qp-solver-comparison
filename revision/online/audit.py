"""Validate the actual calls and independently reapply both delivery policies."""
import json
import numpy as np

from revision.closed_loop.model import ANGLE_LIMIT, DESIRED, DT, HOVER, STEPS
from revision.closed_loop.audit import C, H, expected_push, norm, need, step
from .record import (N, DIM, CONFIG, ARMS, PATHS, BUDGET_NS, MIN_REST_NS, PRIMAL_LIMIT,
                     sources, sha)
from .reference import compare

FIXED = {'q','h','F','B','forces','increments'} | {
    key+'_'+field for key in ('P','A','G') for field in ('data','indices','indptr')}


def read(folder):
    def parse(name):
        return json.loads((folder/name).read_text())
    receipt = parse('receipt.json')
    need(set(receipt) == {'design.json','calls.json','paths.json','vectors.npz'}, 'receipt')
    for name, checksum in receipt.items():
        need(sha(folder/name)==checksum, 'hash mismatch ' + name)
    data = [parse(k) for k in ('design.json','calls.json','paths.json')]
    with np.load(folder/'vectors.npz', allow_pickle=False) as archive:
        arrays = dict(archive)
    return *data, arrays


def design_check(info):
    run = info['run']
    need(run in range(3) and info['schema']==1, 'design schema')
    order = ARMS[run:] + ARMS[:run]
    expected = dict(N=40, steps=120, dt=.03, budget_ns=30_000_000, angle_limit_rad=.10,
                    primal_limit=1.e-7, order=list(order), commands=json.loads(json.dumps(CONFIG)),
                    source=sources())
    need(all(info[k]==v for k,v in expected.items()), 'different model, settings, or source')
    if info['timed']:
        env = info['environment']
        need(info['min_rest_ns']==2_000_000 and env['platform']=='Linux'
             and len(env['affinity'])==1 and info['blas']
             and all(b['threads']==1 for b in info['blas']), 'affinity, pacing or BLAS')
        need(0 < info['started_unix_ns'] < info['ended_unix_ns'], 'time interval')
    else:
        need(all(info[k] is None for k in ('min_rest_ns','started_unix_ns','ended_unix_ns')),
             'timed fields in functional check')
    return order


def checked_durations(calls, info):
    previous = None
    for i, r in enumerate(calls):
        need(r['id']==i and r['arm'] in ARMS, 'call key')
        if not info['timed']:
            need(all(r[k] is None for k in ('start_ns','end_ns','ns','late','rest_ns')),
                 'timing present in functional record')
            continue
        dt = r['end_ns']-r['start_ns']
        need(dt > 0 and dt == r['ns'] and r['late'] == (dt > BUDGET_NS)
             and r['rest_ns']==max(MIN_REST_NS, dt), 'timestamp or late label')
        if previous:
            need(r['start_ns']-previous['end_ns'] >= previous['rest_ns'], 'short pacing interval')
        previous = r
    if info['timed']:
        span = calls[-1]['end_ns'] - calls[0]['start_ns'] + calls[-1]['rest_ns']
        need(span <= info['ended_unix_ns']-info['started_unix_ns'] + 1_000_000,
             'monotonic interval outside wall interval')


def online_gate(model, r, data):
    x0 = data['state']
    need(x0.shape==(13,) and np.isfinite(x0).all(), 'invalid input state')
    compare(data['q'], model.q, 'linear term')
    compare(data['b'], model.rhs(x0), 'initial dynamics constraint')
    if r['t']==-1:
        compare(x0, DESIRED, 'priming state')
    if r['error'] is not None:
        need(not r['found'] and r['status']=='None' and 'x' not in data, 'exception')
    elif r['arm']=='piqp':
        need(r['found']==(r['status'].split('.')[-1]=='PIQP_SOLVED'), 'PIQP status')
    else:
        need(r['found']==(r['status_val']==1) and r['found']==(r['status']=='solved'),
             'OSQP status')
    x = data.get('x')
    finite = bool(x is not None and x.shape==(DIM,) and np.isfinite(x).all())
    need(r['finite_primal']==finite, 'finite flag')
    primal = None
    if finite:
        # Rebuild residuals in stage coordinates, independently of the saved CSC layout.
        states = x[:13*N].reshape(N, 13)
        u = x[13*N:].reshape(N, 12)
        pred = np.vstack((x0, states[:-1])) @ model.F.T + u @ model.B.T
        eq = norm(states - pred)
        ineq = float(max(0., np.max(u @ C.T - H)))
        primal = max(eq/max(1., norm(model.F @ x0)), ineq/max(1., norm(H)))
        compare([r['eq'], r['ineq_N'], r['relative_primal']], [eq, ineq, primal],
                'independent online residuals', atol=1.e-10)
    else:
        need(all(r[k] is None for k in ('eq','ineq_N','relative_primal')), 'unexpected residuals')
    passed = r['found'] and finite and primal <= PRIMAL_LIMIT
    need(passed == r['passed'], 'primal acceptance')
    return passed


def calls_checked(info, calls, arrays, model):
    model.check_fixed(arrays)
    checked_durations(calls, info)
    expected = FIXED.copy()
    checked = []
    for r in calls:
        i = r['id']
        names = {v: f'{i}_{v}' for v in ('q','b','state','x','y','z')}
        data = {v: arrays[k] for v,k in names.items() if k in arrays}
        expected.update(names[v] for v in data)
        passed = online_gate(model, r, data)
        ref = model.optimum(data['state'])
        diag = model.candidate(ref, data)
        checked.append(dict(**r, **diag, run=info['run'], screened=passed and diag['cost_pass']))
    need(set(arrays)==expected, 'unpaired archived vectors')
    return checked


def walk(policy, arm, path, calls, arrays, references):
    """Apply the recorded policy using independently verified candidates."""
    rows = []
    x = DESIRED.copy()
    held = HOVER.copy()
    last = -1
    hit = False
    need(0 < len(path) <= STEPS, 'episode length')
    for t, entry in enumerate(path):
        need(not hit and entry['t']==t, 'continued past marker or skipped a tick')
        cid = entry['call']
        r = calls[cid]
        need(r['arm']==arm and r['t']==t and policy in r['recipients'], 'policy binding')
        compare(arrays[f'{cid}_state'], x, 'solver called on a different state', atol=1.e-9)
        valid = r['passed'] and not (policy=='deadline' and r['late'])
        if valid:
            last = t
            held = arrays[f'{cid}_x'][13*N:13*N+12]
        need(entry['accepted']==valid and entry['last_accepted']==last, 'hold rule')
        need(np.array_equal(held, entry['command']), 'delivery mismatch')
        violation = float(max(0., np.max(C @ held - H)))
        need(violation <= PRIMAL_LIMIT*norm(H) + 1.e-10, 'applied force violation')
        x = step(x, held, expected_push(t))
        compare(entry['state_after'], x, 'plant transition', atol=1.e-9)
        hit = bool(norm(x[:3]) > ANGLE_LIMIT)
        need(hit==entry['marker'], 'attitude marker')
        ref = references[r['reference']]
        rows.append(dict(**r, policy=policy, delivered=valid, held=not valid,
                         initial_hover=last<0, age=None if last<0 else t-last,
                         applied_error_N=norm(held-ref.u[:12]), applied_violation_N=violation,
                         position_mm=float(np.linalg.norm(x[3:6]-DESIRED[3:6])*1000.),
                         angle_deg=float(np.degrees(np.linalg.norm(x[:3]))),
                         peak_component_rad=norm(x[:3]), marker=hit))
    need(hit or len(path)==STEPS, 'premature stop')
    return rows


def pairing(run, arm, paths, rows):
    """Verify common calls through the first decision difference, then separate solves."""
    deadline, free = (rows[arm,p] for p in PATHS)
    first_decision = first_input = first_above = None
    deltas = []
    shared = 0
    for t,(a,b) in enumerate(zip(deadline, free)):
        same = a['id']==b['id']
        need(same==(first_decision is None), 'unjustified common or distinct calls')
        shared += int(same)
        if first_decision is None and a['delivered'] != b['delivered']:
            need(a['late'] and a['passed'] and not a['delivered'], 'unexpected divergence')
            first_decision = t
        pa, pb = (paths[arm][p][t] for p in PATHS)
        delta = norm(np.array(pa['command'])-pb['command'])
        deltas.append(delta)
        if delta and first_input is None:
            first_input = t
        if delta>1.e-9 and first_above is None:
            first_above = t
        if first_decision is None:
            need(delta==0. and pa['state_after']==pb['state_after'], 'mismatch before divergence')
    if first_decision is None:
        need(len(deadline)==len(free), 'uncoupled stopping times without a divergence')
    return dict(run=run, arm=arm, first_decision_t=first_decision, first_input_t=first_input,
                first_input_gt_1e_minus9_N_t=first_above, shared=shared,
                joint_exposures=len(deltas), max_command_delta_N=max(deltas),
                unique_calls=len(deadline)+len(free)-shared)


def verify(info, calls, paths, arrays, model):
    order = design_check(info)
    run = info['run']
    need(set(paths)==set(ARMS) and all(set(v)==set(PATHS) for v in paths.values()),
         'missing policy or solver setting')
    calls = calls_checked(info, calls, arrays, model)
    refs = list(model.cache.values())
    rows = {(a,p): walk(p, a, paths[a][p], calls, arrays, refs)
            for a in ARMS for p in PATHS}
    pairs = [pairing(run, a, paths, rows) for a in ARMS]
    expected = [(a,-1,[]) for a in order]
    for t in range(STEPS):
        for a in order:
            users = [p for p in PATHS if t<len(rows[a,p])]
            if len(users)==2 and rows[a,users[0]][t]['id']==rows[a,users[1]][t]['id']:
                expected.append((a,t,users))
            else:
                for p in (users if (t+run)%2==0 else users[::-1]):
                    expected.append((a,t,[p]))
    need([(r['arm'], r['t'], r['recipients']) for r in calls]==expected, 'call order')
    need(len(calls)==len(ARMS)+sum(p['unique_calls'] for p in pairs), 'double counting')
    return calls, rows, pairs
