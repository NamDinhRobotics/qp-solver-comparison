"""Collect or audit the deterministic inscribed-square companion. No clocks."""
import argparse
import json
from pathlib import Path
import platform

import numpy as np
import scipy

from revision.closed_loop import __main__ as outer
from revision.closed_loop.audit import TOL, independent_model, need, norm
from revision.closed_loop.model import ANGLE_LIMIT, DESIRED, DT, HORIZON, PHASES, STEPS
from .checks import MU, SLOPE, circle, controller, local, validate

EPS_N = 1.e-7
METRICS = ('position_mm','attitude_deg')


def sources():
    here = Path(__file__).resolve().parent
    files = [here/'__init__.py',here/'checks.py',here/'__main__.py',
             here.parent/'closed_loop/periodic.py']
    return dict(closed=outer.source_hashes(),
                companion={str(p.relative_to(here.parent)):outer.sha(p) for p in files})


def describe(d):
    n = len(d['command'])
    hit = norm(d['state'][-1,:3]) > ANGLE_LIMIT
    excess = circle(d['command'])
    return dict(ticks=n, exit_transition=n if hit else None, exit_s=DT*n if hit else None,
                pre_exit=n-int(hit), outside_ticks=int((excess.max(axis=1)>EPS_N).sum()),
                outside_foot_ticks=int((excess>EPS_N).sum()),
                min_circle_margin_N=-float(excess.max()))


def rms(x, n):
    error = x[1:n+1,:6] - DESIRED[:6]
    def length(v):
        return float(np.sqrt(np.mean(np.sum(v*v,axis=1))))
    return dict(position_mm=1000.*length(error[:,3:]),
                attitude_deg=float(np.degrees(length(error[:,:3]))))


def compare(a, b, n):
    left, right = rms(a,n), rms(b,n)
    return dict(outer=left, inner=right,
                inner_minus_outer={m:right[m]-left[m] for m in METRICS})


def spans(group, which):
    sample = [r[which] for r in group if r[which] is not None]
    if not sample:
        return None
    return dict(pairs=len(sample), **{
        side:{m:outer.stats([r[side][m] for r in sample]) for m in METRICS}
        for side in ('outer','inner','inner_minus_outer')})


def totals(rows, side):
    a = [r[side] for r in rows]
    return dict(ticks=sum(r['ticks'] for r in a),
                completed=sum(r['exit_transition'] is None for r in a),
                exits=[r['exit_transition'] for r in a if r['exit_transition'] is not None],
                outside_ticks=sum(r['outside_ticks'] for r in a),
                outside_foot_ticks=sum(r['outside_foot_ticks'] for r in a),
                min_circle_margin_N=min(r['min_circle_margin_N'] for r in a))


def analyze(original, tightened, baseline, ctrl):
    A, B = independent_model()
    point = local(ctrl,A,B)
    outer.check_same(baseline['local']['radius'],point['radius'])
    names = {key+'_'+field for _,_,key in outer.cases() for field in outer.KEYS}
    need(set(tightened)==names|{'forces_N'} and
         np.array_equal(original['forces_N'],tightened['forces_N']), 'replay contents or pushes')
    rows, states, checks, events = [], [], [], []
    for kind, phase, key in outer.cases():
        a,b = [{v:archive[key+'_'+v] for v in outer.KEYS} for archive in (original,tightened)]
        need(np.array_equal(a['planned_losses'],b['planned_losses']), 'unmatched schedule')
        checks.append(validate(kind,phase,b,A,B))
        left, right = describe(a), describe(b)
        overlap = min(left['ticks'],right['ticks'])
        change = np.max(abs(a['command'][:overlap]-b['command'][:overlap]),axis=1)
        rows.append(dict(policy=kind, phase=phase, outer=left, inner=right, overlap=overlap,
                         changed_ticks=int((change>EPS_N).sum()), max_delta_N=float(change.max())))
        states.append((a['state'],b['state']))
        # A common time index need not have the same state after the first change.
        prior = circle(a['command']).max(axis=1)
        current = circle(b['command']).max(axis=1)
        for t in np.flatnonzero(prior>EPS_N):
            events.append(dict(policy=kind,phase=phase,t=int(t),outer_excess_N=float(prior[t]),
                               inner_margin_N=-float(current[t]) if t<overlap else None,
                               delta_N=float(change[t]) if t<overlap else None))
    need(len(rows)==baseline['cases']==73,'missing episodes')
    common = min(r[k]['pre_exit'] for r in rows for k in ('outer','inner'))
    need(common>0,'no common pre-exit prefix')
    for row, (a,b) in zip(rows,states,strict=True):
        row['common'] = compare(a,b,common)
        complete = row['inner']['pre_exit']==row['outer']['pre_exit']==STEPS
        row['full'] = compare(a,b,STEPS) if complete else None
    groups = {}
    for kind in PHASES:
        g = [r for r in rows if r['policy']==kind]
        groups[kind] = dict(outer=totals(g,'outer'), inner=totals(g,'inner'),
                            changed_episodes=sum(r['changed_ticks']>0 for r in g),
                            common=spans(g,'common'), full=spans(g,'full'))
    need(len(events)==totals(rows,'outer')['outside_ticks'], 'baseline event count')
    return dict(schema=1, timed=False, N=HORIZON, dt_s=DT, steps=STEPS, marker_rad=ANGLE_LIMIT,
                mu=MU, inner_slope=SLOPE, circle_count_threshold_N=EPS_N,
                tolerance=TOL, max_residuals={k:max(c[k] for c in checks) for k in checks[0]},
                cases=len(rows), common_steps=common, outer=totals(rows,'outer'),
                inner=totals(rows,'inner'), local=point, policies=groups, episodes=rows,
                outer_circle_events=events)


def run(base, out, verify=None):
    need(not out.exists(), 'output must be new')
    signature = dict(schema=1, source=sources(), base_manifest=outer.sha(base/'manifest.json'))
    baseline = outer.verify(base)
    ctrl = controller()
    if verify is None:
        out.mkdir(parents=True, exist_ok=False)
        root = out
        with (out/'replays.npz').open('xb') as f:
            np.savez_compressed(f, **outer.calculate(ctrl))
    else:
        root = verify
        manifest = json.loads((root/'manifest.json').read_text())
        need(all(manifest[k]==v for k,v in signature.items()), 'source or baseline mismatch')
        need(set(manifest['files'])=={'replays.npz','summary.json'} and
             all(outer.sha(root/k)==v for k,v in manifest['files'].items()),'recording digest')
    with np.load(base/'replays.npz',allow_pickle=False) as original, \
         np.load(root/'replays.npz',allow_pickle=False) as tightened:
        report = analyze(original,tightened,baseline,ctrl)
    need(sources()==signature['source'] and outer.sha(base/'manifest.json')==signature['base_manifest'],
         'source or baseline changed during audit')
    if verify is not None:
        outer.check_same(json.loads((root/'summary.json').read_text()),report)
        signature['verified_manifest'] = outer.sha(root/'manifest.json')
        out.mkdir(parents=True,exist_ok=False)
    outer.dump_json(out/'summary.json',report)
    signature.update(files={p.name:outer.sha(p) for p in out.iterdir()},
                     software=dict(python=platform.python_version(),numpy=np.__version__,
                                   scipy=scipy.__version__,platform=platform.system()))
    outer.dump_json(out/'manifest.json',signature)
    return report


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--base',type=Path,required=True,help='closed-loop-01 directory')
    p.add_argument('--verify',type=Path,help='audit a previous companion directory')
    p.add_argument('--out',type=Path,required=True,help='fresh output directory')
    a = p.parse_args()
    report = run(a.base,a.out,a.verify)
    print('Verified',report['cases'],'pairs, common prefix',report['common_steps'])
    for side in ('outer','inner'):
        print(side,report[side])
    print('Local radii',report['local']['radius'])


if __name__ == '__main__':
    main()
