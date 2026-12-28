"""Check guarded online rollouts and summarize physical calls separately from exposures."""
import argparse
from revision.runtime_checks import blas_inventory
from collections import Counter
import csv
from datetime import datetime
import json
from pathlib import Path
from statistics import median

import numpy as np

from revision import check_guard
from revision.closed_loop.audit import need
from revision.closed_loop.model import STEPS
from .audit import read, verify
from .record import ARMS, PATHS, dump, sha
from .reference import Reference, REF_TOL, COST_TOL


def span(values):
    values = list(values)
    if not values:
        return None
    return dict(median=median(values), minimum=min(values), maximum=max(values))


def maximum(rows, key):
    return max((x[key] for x in rows if x[key] is not None), default=None)


def request_stats(rows):
    timed = rows[0]['ns'] is not None
    elapsed = sorted(r['ns'] for r in rows) if timed else []
    finite = [x for x in rows if x['finite_primal']]
    valid = [x for x in rows if x['passed']]
    return dict(
        n=len(rows), valid=len(valid), invalid=len(rows)-len(valid),
        status_fail=sum(not r['found'] for r in rows),
        finite_fail_after_status=sum(r['found'] and not r['finite_primal'] for r in rows),
        primal_fail_after_status=sum(r['found'] and not r['passed'] for r in finite),
        screened=sum(r['screened'] for r in rows),
        cost_fail_after_valid=sum(not r['cost_pass'] for r in valid),
        late=sum(r['late'] for r in rows) if timed else None,
        invalid_late=sum(not r['passed'] and r['late'] for r in rows) if timed else None,
        valid_late=sum(r['late'] for r in valid) if timed else None,
        median_ms=median(elapsed)/1.e6 if timed else None,
        p99_ms=elapsed[(99*len(elapsed)+99)//100-1]/1.e6 if timed else None,
        max_ms=max(elapsed)/1.e6 if timed else None,
        max_relative_primal=maximum(finite, 'relative_primal'),
        max_candidate_first_N=maximum(finite, 'candidate_first_N'),
        max_valid_first_N=maximum(valid, 'candidate_first_N'),
        max_valid_cost_distance=maximum(valid, 'cost_distance'),
        max_valid_tracking_distance=maximum(valid, 'tracking_distance'),
        max_reference_kkt=maximum(rows, 'ref_kkt'))


def exposure_stats(rows):
    delivered = [r for r in rows if r['delivered']]
    return dict(**request_stats(rows), delivered=len(delivered), held=len(rows)-len(delivered),
                hover=sum(r['initial_hover'] for r in rows), max_command_age=maximum(rows,'age'),
                delivered_cost_fail=sum(not r['cost_pass'] for r in delivered),
                max_delivered_first_N=maximum(delivered,'candidate_first_N'),
                max_applied_error_N=maximum(rows,'applied_error_N'),
                max_applied_violation_N=maximum(rows,'applied_violation_N'))


def rms(rows, key):
    return float(np.sqrt(np.mean(np.square([r[key] for r in rows]))))


def metrics(rows):
    result = exposure_stats(rows)
    result.update(rms_position_mm=rms(rows, 'position_mm'),
                  rms_attitude_deg=rms(rows, 'angle_deg'),
                  peak_component_rad=maximum(rows, 'peak_component_rad'))
    return result


def summary(calls, tracks, pairs):
    primes = [r for r in calls if r['t'] < 0]
    unique = [r for r in calls if r['t'] >= 0]
    common = min(len(rows)-int(rows[-1]['marker']) for rows in tracks.values())
    need(common>0, 'empty comparison prefix')
    total = sum(map(len, tracks.values()))
    shared = sum(r['shared'] for r in pairs)
    need(len(unique)+shared==total, 'exposure count')
    physical, policies, episodes = {}, {}, []
    for arm in ARMS:
        chosen = [r for r in unique if r['arm']==arm]
        physical[arm] = dict(**request_stats(chosen),
                             statuses=dict(Counter(r['status'] for r in chosen)),
                             shared=sum(len(r['recipients'])==2 for r in chosen))
        policies[arm] = {}
        for policy in PATHS:
            group = []
            for (run,a,p), rows in sorted(tracks.items()):
                if a!=arm or p!=policy:
                    continue
                group.append(rows)
                marker = rows[-1]['marker']
                row = dict(run=run, arm=a, policy=p, complete=not marker,
                           exit_transition=len(rows) if marker else None, **metrics(rows))
                row.update({'common_'+k:v for k,v in metrics(rows[:common]).items()})
                episodes.append(row)
            complete = [r for r in group if not r[-1]['marker']]
            def compare_runs(which):
                return dict(position_mm=span(rms(z,'position_mm') for z in which),
                            attitude_deg=span(rms(z,'angle_deg') for z in which))
            policies[arm][policy] = dict(
                trajectories=len(group), completed=len(complete),
                exits=[len(r) if r[-1]['marker'] else None for r in group],
                observed=exposure_stats([z for r in group for z in r]),
                common=exposure_stats([z for r in group for z in r[:common]]),
                common_rms=compare_runs([r[:common] for r in group]),
                completed_rms=compare_runs(complete))
    for pair in pairs:
        a,b = [tracks[pair['run'],pair['arm'],p] for p in PATHS]
        k = min(len(r)-int(r[-1]['marker']) for r in (a,b))
        pair['pre_marker_steps'] = k
        for field in ('position_mm','angle_deg'):
            pair['deadline_minus_no_deadline_rms_'+field] = rms(a[:k],field)-rms(b[:k],field)
    return dict(priming=len(primes), priming_invalid=sum(not r['passed'] for r in primes),
                requests=len(unique), shared_requests=shared, policy_exposures=total,
                common_steps=common, unique_by_arm=physical, policies=policies,
                paired=pairs), episodes


def table(path, rows):
    with path.open('x', newline='') as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0]))
        writer.writeheader()
        for row in rows:
            writer.writerow({k: '|'.join(v) if isinstance(v,list) else v for k,v in row.items()})


def audit(roots, out, partial=False, functional=False):
    need(__debug__, 'guard assertions required')
    need(1 <= len(roots) <= 3 and (partial or functional or len(roots)==3), 'run count')
    guards = None if functional else check_guard.campaign(roots)
    model = Reference()
    calls, pairs = [], []
    tracks, trials = {}, {}
    roster = None
    for root in roots:
        if functional:
            folder = root
        else:
            attempt = root/(root/'accepted.txt').read_text().strip()
            folder = attempt/'data'
            meta = json.loads((attempt/'decision.json').read_text())
        info, raw, paths, arrays = read(folder)
        run = info['run']
        need(run not in trials and info['timed']!=functional, 'duplicate run or wrong profile')
        if not functional:
            need(meta['paced']=='1' and not meta['gpu_monitor'] and
                 info['environment']['affinity']==[meta['cpu']], 'guard mismatch')
            for key in ('revision/online/__main__.py','revision/online/record.py',
                        'revision/closed_loop/model.py'):
                need(meta['source'][key]==info['source'][key], 'guard source mismatch')
            need(datetime.fromisoformat(meta['launch']).timestamp() <= info['started_unix_ns']*1.e-9
                 and info['ended_unix_ns']*1.e-9 <= datetime.fromisoformat(meta['ended']).timestamp(),
                 'recording outside guard')
        current = [info['environment'],blas_inventory(info['blas']),info['source']]
        if roster is None:
            roster = current
        need(roster==current, 'mixed software versions, affinity or source code')
        checked, rows, comparison = verify(info,raw,paths,arrays,model)
        calls.extend(checked)
        pairs.extend(comparison)
        tracks.update({(run,a,p):v for (a,p),v in rows.items()})
        trials[run] = dict(order=info['order'], receipt_sha256=sha(folder/'receipt.json'))
    doc, episodes = summary(calls, tracks, pairs)
    doc.update(eligible=not functional and set(trials)=={0,1,2}, timed=not functional,
               N=40, steps=STEPS, budget_ms=30, trials=trials,
               guards=guards, host=roster[0], blas=roster[1], sources=roster[2],
               distinct_reference_states=len(model.cache), reference_limit=REF_TOL,
               cost_limit=COST_TOL, constrained_references=sum(
                   r.direct_active_set for r in model.cache.values()))
    out.mkdir(exist_ok=False)
    dump(out/'summary.json',doc)
    table(out/'calls.csv',calls)
    table(out/'exposures.csv',[v for rows in tracks.values() for v in rows])
    table(out/'episodes.csv',episodes)
    table(out/'paired.csv',pairs)
    model.export(out)
    dump(out/'receipt.json',{f.name:sha(f) for f in sorted(out.iterdir())})
    return doc


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('roots', nargs='+', type=Path, help='accepted guard root(s), preferably 0 1 2')
    parser.add_argument('--out', type=Path, required=True)
    parser.add_argument('--partial', action='store_true', help='allow fewer than three guarded runs')
    parser.add_argument('--functional', action='store_true', help='only untimed --check-only folders')
    args = parser.parse_args()
    result = audit(args.roots,args.out,args.partial,args.functional)
    print({k:result[k] for k in ('eligible','requests','shared_requests',
                               'policy_exposures','common_steps','distinct_reference_states')})
    for arm in ARMS:
        print(arm, result['unique_by_arm'][arm])
        for path in PATHS:
            v=result['policies'][arm][path]
            print(path, 'completed', v['completed'], 'held',v['observed']['held'],
                  'common RMS', v['common_rms'])


if __name__=='__main__':
    main()
