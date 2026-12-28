"""Offline circular-friction diagnostic on applied standing commands."""
import argparse
from collections import Counter
from pathlib import Path

import numpy as np

from revision import check_guard, provenance
from revision.online import audit as online
from revision.online.record import N, PATHS, PRIMAL_LIMIT
from revision.online.reference import Reference, compare
from revision.persistent import verify as native
from revision.persistent.audit import guard
from . import __main__ as imposed
from .audit import C, H, TOL, expected_push, need, norm, step
from .model import ANGLE_LIMIT, DESIRED, HOVER, STEPS

MU = .6
EPS = 1.e-6  # absolute newtons, independent of the normalized online gate
GATE_N = PRIMAL_LIMIT * norm(H)
STUDIES = ('closed', 'online', 'persistent')


def episode(commands, origins, ceiling, **labels):
    """Count a policy tick once even if several feet exceed the circular cone."""
    u = np.asarray(commands, dtype=float)
    n = len(origins)
    need(0 < n <= STEPS and u.shape == (n, 12) and np.isfinite(u).all(), 'commands')
    feet = u.reshape(n, 4, 3)
    z = feet[:, :, 2]
    need(z.min() > 0., 'nonpositive applied normal force')
    square = np.max(u @ C.T - H, axis=1)
    need(square.max() <= ceiling + 1.e-10, 'outside recorded force tolerance')
    tangent = np.hypot(feet[:, :, 0], feet[:, :, 1])
    residual = tangent - MU*z
    bad = residual > EPS
    where = np.flatnonzero(bad.any(axis=1))
    events = [dict(t=int(t), origin=origins[t], feet=np.flatnonzero(bad[t]).tolist(),
                   excess_N=float(residual[t].max())) for t in where]
    return dict(**labels, ticks=n, outside_ticks=len(where), outside_foot_ticks=int(bad.sum()),
                outside_at_gate_ticks=int((residual.max(axis=1) > GATE_N).sum()),
                square_outside_ticks=int((square > EPS).sum()),
                max_square_excess_N=max(0., float(square.max())),
                max_circle_excess_N=max(0., float(residual.max())),
                min_circle_margin_N=-float(residual.max()),
                max_utilization=float(np.max(tangent/(MU*z))),
                min_fz_N=float(z.min()), max_fz_N=float(z.max()),
                origins=dict(Counter(origins)), events=events)


def summarize(rows):
    need(rows, 'no episodes')
    total = {k: sum(r[k] for r in rows) for k in
             ('ticks','outside_ticks','outside_foot_ticks','outside_at_gate_ticks','square_outside_ticks')}
    for k in ('max_fz_N','max_utilization','max_circle_excess_N','max_square_excess_N'):
        total[k] = max(r[k] for r in rows)
    for k in ('min_fz_N','min_circle_margin_N'):
        total[k] = min(r[k] for r in rows)
    counts = Counter()
    outside = Counter()
    for r in rows:
        counts.update(r['origins'])
        outside.update(e['origin'] for e in r['events'])
    return dict(**total, episodes=len(rows), completed=sum(r['completed'] for r in rows),
                affected_episodes=sum(bool(r['events']) for r in rows),
                foot_ticks=4*total['ticks'], origins=dict(counts), outside_origins=dict(outside))


def imposed_rows(root):
    # Existing verifier checks the manifest, all plans, interventions and transitions.
    summary = imposed.verify(root)
    rows = []
    with np.load(root/'replays.npz', allow_pickle=False) as z:
        for kind, phase, key in imposed.cases():
            u = z[key+'_command']
            lost = z[key+'_planned_losses']
            origins = []
            prior = False
            for t in range(len(u)):
                if kind in ('late','predict'):
                    origin = 'delayed' if t else 'hover'
                elif lost[t]:
                    origin = ('advance' if kind == 'buffer' else 'hold') if prior else 'hover'
                else:
                    prior, origin = True, 'new'
                origins.append(origin)
            rows.append(episode(u, origins, TOL, group=kind, phase=phase,
                                completed=norm(z[key+'_state'][-1,:3]) <= ANGLE_LIMIT))
    need(len(rows) == summary['cases'] == 73 and
         sum(r['ticks'] for r in rows) == summary['plans_checked'], 'imposed coverage')
    return rows


def applied(policy, arm, path, calls, arrays):
    """Reconstruct holds from verified gate decisions and the original first block."""
    state, command, last = DESIRED.copy(), HOVER.copy(), -1
    commands, origins, used = [], [], []
    need(0 < len(path) <= STEPS, 'duration')
    for t, item in enumerate(path):
        i = item['call']
        need(0 <= i < len(calls), 'call ID')
        r = calls[i]
        need(r['id']==i and r['arm']==arm and item['t']==t==r['t'] and
             policy in r['recipients'], 'path or tick mismatch')
        compare(arrays[f'{i}_state'], state, 'state at request', atol=1.e-9)
        take = r['passed'] and (policy=='no_deadline' or not r['late'])
        if take:
            command = arrays[f'{i}_x'][13*N:13*N+12]
            last = t
        need(item['accepted'] == take and item['last_accepted']==last and
             np.array_equal(command, item['command']), 'applied command mismatch')
        if 'age' in item:
            need(item['age']==(t-last if last>=0 else None) and item['initial_hover']==(last<0),
                 'inconsistent age or initial command')
        commands.append(item['command'])
        origins.append('new' if take else ('hover' if last<0 else 'hold'))
        used.append(dict(r, delivered=take))
        state = step(state, command, expected_push(t))
        compare(item['state_after'], state, 'plant transition', atol=1.e-9)
        hit = norm(state[:3]) > ANGLE_LIMIT
        need(hit==item['marker'] and (not hit or t+1==len(path)), 'marker')
    need(hit or len(path)==STEPS, 'premature end')
    return commands, origins, used


def measured(root, study, run, model):
    provenance.recording_sources(root, study)
    folder = provenance.trial(root)
    info, calls, paths, arrays = online.read(folder)
    need(info['timed'] is True and info['run']==run, 'mode or run ID')
    source = guard(root, folder, info)
    source['receipt_sha256'] = provenance.sha(folder/'receipt.json')
    if study == 'online':
        order = online.design_check(info)
        online.checked_durations(calls, info)
        need(all(set(p)==set(PATHS) for p in paths.values()), 'missing policy')
    else:
        order = native.design(info)
        native.timers(info, calls)
        paths = {a: {'deadline': p} for a,p in paths.items()}
    need(set(paths)==set(order), 'missing arm')
    model.check_fixed(arrays)
    for r in calls:
        i = r['id']
        data = {k:arrays[f'{i}_{k}'] for k in ('state','q','b','x') if f'{i}_{k}' in arrays}
        online.online_gate(model, r, data)
    rows, tracks, users = [], {}, {}
    for arm in order:
        for policy, path in paths[arm].items():
            commands, origins, used = applied(policy, arm, path, calls, arrays)
            tracks[arm,policy] = used
            for r in used:
                users.setdefault(r['id'], set()).add(policy)
            rows.append(episode(commands, origins, GATE_N, group=arm+'/'+policy, run=run,
                                completed=not path[-1]['marker']))
        if study == 'online':
            online.pairing(run, arm, paths, tracks)
    expected = [(a,-1,[]) for a in order]
    for t in range(STEPS):
        for arm in order:
            active = [p for p in PATHS if p in paths[arm] and t<len(paths[arm][p])]
            if len(active)==2 and len({paths[arm][p][t]['call'] for p in active})==1:
                expected.append((arm,t,active))
            else:
                expected.extend((arm,t,[p]) for p in (active if (t+run)%2==0 else active[::-1]))
    need([(r['arm'],r['t'],r['recipients']) for r in calls]==expected, 'recorded call order')
    need(set(users)==set(range(len(order),len(calls))) and
         all(sorted(v)==sorted(calls[k]['recipients']) for k,v in users.items()),
         'unpaired requests')
    source.update(run=run, requests=len(users), policy_ticks=sum(r['ticks'] for r in rows))
    return rows, source


def audit(data, partial=False):
    need(__debug__, 'guard assertions required')
    plan = provenance.plan()
    planned = {k:provenance.items(plan[k]) for k in STUDIES}
    need([len(planned[k]) for k in STUDIES]==[1,3,3], 'feedback plan')
    missing = [v for names in planned.values() for v in names if not (data/v).exists()]
    need(partial or not missing, 'missing feedback recordings: '+', '.join(missing))
    guarded = [data/v for k in STUDIES[1:] for v in planned[k] if v not in missing]
    if guarded:
        report = check_guard.campaign(guarded)
        need(all(r['cpu']==12 and r['paced']=='1' and not r['gpu'] for r in report['runs']),
             'unexpected guard profile')
        model = Reference()  # fixed matrices only, no candidate or reference solves
    studies, sources = {}, {}
    for study, labels in planned.items():
        rows = []
        for run, name in enumerate(labels):
            if name in missing:
                continue
            root = data/name
            if study == 'closed':
                rows.extend(imposed_rows(root))
                sources[name] = dict(manifest_sha256=provenance.sha(root/'manifest.json'))
            else:
                records, sources[name] = measured(root, study, run, model)
                rows.extend(records)
        if rows:
            groups = {k:summarize([r for r in rows if r['group']==k])
                      for k in sorted({r['group'] for r in rows})}
            studies[study] = dict(totals=summarize(rows), groups=groups, episodes=rows)
    need(studies, 'no feedback recordings')
    return dict(schema=1, eligible=not partial and not missing, planned=planned,
                missing=missing, mu=MU, normal_limits_N=[5.,250.], epsilon_N=EPS,
                gate_N=GATE_N, units='applied policy ticks including holds and initial hover',
                script_sha256=provenance.sha(Path(__file__)), sources=sources, studies=studies)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--data', type=Path, required=True)
    parser.add_argument('--out', type=Path, required=True)
    parser.add_argument('--partial', action='store_true', help='allow missing planned roots')
    args = parser.parse_args()
    report = audit(args.data, args.partial)
    imposed.dump_json(args.out, report)
    print('Eligible', report['eligible'])
    for study, result in report['studies'].items():
        d = result['totals']
        print(study, d['outside_ticks'], 'of', d['ticks'], 'maximum excess N', d['max_circle_excess_N'])


if __name__ == '__main__':
    main()
