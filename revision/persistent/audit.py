"""Reconstruct all deadline decisions and compare common pre-exit prefixes."""
import argparse
from revision.runtime_checks import blas_inventory
from collections import Counter
from datetime import datetime
import json
from pathlib import Path

from revision import check_guard
from revision.online.analyze import (exposure_stats, maximum, metrics, request_stats,
                                     rms, span, table)
from revision.online.audit import read
from revision.online.record import need, dump, sha
from revision.online.reference import Reference, REF_TOL, COST_TOL
from .record import ARMS
from .verify import verify


def origins(rows, key):
    return dict(Counter(r[key] for r in rows if r[key] is not None))


def diagnostics(rows):
    return dict(**exposure_stats(rows), setups=sum(r['setup'] for r in rows),
                statuses=dict(Counter(r['status'] for r in rows)),
                decisions=dict(Counter(r['decision'] for r in rows)),
                workspaces=origins(rows, 'workspace_origin'),
                guesses=origins(rows, 'guess_origin'),
                max_candidate_kkt=maximum(rows, 'candidate_kkt_max'),
                missing_candidate_kkt=sum(r['candidate_kkt_max'] is None for r in rows),
                steps_with_penalty_updates=sum(bool(r['rho_updates']) for r in rows),
                iterations=span(r['iterations'] for r in rows if r['iterations'] is not None))


def summary(calls, tracks):
    primes = [r for r in calls if r['t'] < 0]
    common = min(len(v)-int(v[-1]['marker']) for v in tracks.values())
    need(common>0, 'no common pre-marker prefix')
    count = sum(len(v) for v in tracks.values())
    need(count+len(primes)==len(calls), 'call count')
    by_arm, episodes = {}, []
    for arm in ARMS:
        group = []
        for (run,a), rows in sorted(tracks.items()):
            if a != arm:
                continue
            group.append(rows)
            hit = rows[-1]['marker']
            rec = dict(run=run, arm=arm, completed=not hit,
                       exit_transition=len(rows) if hit else None, **metrics(rows))
            rec.update({'common_'+k:v for k,v in metrics(rows[:common]).items()})
            episodes.append(rec)
        all_rows = [r for rows in group for r in rows]
        completed = [v for v in group if not v[-1]['marker']]
        updates = [r for r in all_rows if r['t']>0]
        def compare(subset):
            return dict(position_mm=span(rms(v,'position_mm') for v in subset),
                        attitude_deg=span(rms(v,'angle_deg') for v in subset))
        by_arm[arm] = dict(trajectories=len(group), completed=len(completed),
            exits=[len(v) if v[-1]['marker'] else None for v in group],
            priming=request_stats([r for r in primes if r['arm']==arm]),
            initial=diagnostics([v[0] for v in group]),
            updates=diagnostics(updates) if updates else None,
            observed=diagnostics(all_rows),
            common=diagnostics([r for v in group for r in v[:common]]),
            common_rms=compare([v[:common] for v in group]),
            completed_rms=compare(completed))
    return dict(priming=len(primes), priming_invalid=sum(not p['passed'] for p in primes),
                requests=count, common_steps=common, policies=by_arm, episodes=episodes)


def guard(root, folder, info):
    trial = folder.parent
    decision = json.loads((trial/'decision.json').read_text())
    need(decision['paced']=='1' and not decision['gpu_monitor'] and
         decision['cpu']==12 and info['environment']['affinity']==[12], 'wrong guard')
    need(all(decision['source'].get(k)==v for k,v in info['source'].items()
             if k.startswith('revision/')), 'recorder changed after guard start')
    need(datetime.fromisoformat(decision['launch']).timestamp()<=info['started_unix_ns']*1.e-9
         and info['ended_unix_ns']*1.e-9<=datetime.fromisoformat(decision['ended']).timestamp(),
         'request outside guard')
    return dict(root=root.name, decision_sha256=sha(trial/'decision.json'),
                load_sha256=sha(trial/'load.csv'))


def audit(roots, out, partial=False, functional=False):
    need(__debug__, 'the shared guard verifier requires assertions')
    need(1<=len(roots)<=3 and (partial or functional or len(roots)==3), 'run count')
    campaign = None if functional else check_guard.campaign(roots)
    model = Reference()
    calls, tracks, trials, settings = [], {}, {}, {}
    profile = None
    for root in roots:
        folder = root if functional else root/(root/'accepted.txt').read_text().strip()/'data'
        info, raw, paths, data = read(folder)
        run = info['run']
        need(run not in trials and info['timed'] is (not functional), 'duplicate or wrong mode')
        receipt = dict(order=info['order'], receipt_sha256=sha(folder/'receipt.json'))
        if not functional:
            receipt.update(guard(root, folder, info))
        current = {k:v for k,v in info.items() if k not in
                   ('run','order','started_unix_ns','ended_unix_ns')}
        current['blas'] = blas_inventory(current['blas'])
        if profile is None:
            profile = current
        need(current==profile, 'mixed collection environments')
        checked, episodes = verify(info, raw, paths, data, model)
        for row in checked:
            effective = row['settings']
            if effective is not None:
                key = json.dumps(effective, sort_keys=True)
                settings.setdefault(key, len(settings))
        trials[run] = receipt
        calls.extend(checked)
        tracks.update({(run,arm):v for arm,v in episodes.items()})
    report = summary(calls, tracks)
    report.update(schema=1, complete=not functional and set(trials)=={0,1,2},
                  timed=not functional, profile=profile, trials=trials, guards=campaign,
                  reference_kkt_threshold=REF_TOL, objective_threshold=COST_TOL,
                  references=len(model.cache),
                  constrained_references=sum(x.direct_active_set for x in model.cache.values()),
                  max_reference_kkt=max(r['ref_kkt'] for r in calls),
                  effective_settings=[json.loads(k) for k in settings])
    def flat(rows):
        output = []
        for row in rows:
            x = row.copy()
            cfg = x.pop('settings')
            x['settings_id'] = settings[json.dumps(cfg,sort_keys=True)] if cfg else None
            output.append(x)
        return output
    out.mkdir(parents=True, exist_ok=False)
    model.export(out)
    table(out/'calls.csv', flat(calls))
    table(out/'exposures.csv', flat([row for k in sorted(tracks) for row in tracks[k]]))
    table(out/'episodes.csv', report['episodes'])
    dump(out/'summary.json', report)
    dump(out/'receipt.json', {path.name:sha(path) for path in sorted(out.iterdir())})
    return report


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('guards', type=Path, nargs='+')
    parser.add_argument('--out', type=Path, required=True)
    parser.add_argument('--partial', action='store_true', help='audit one or two selected guard runs')
    parser.add_argument('--functional', action='store_true', help='read check-only directories')
    args = parser.parse_args()
    result = audit(args.guards, args.out, args.partial, args.functional)
    print('requests', result['requests'], 'common prefix', result['common_steps'])
    for arm, data in result['policies'].items():
        print(arm, 'completed', data['completed'], 'decisions', data['observed']['decisions'])


if __name__ == '__main__':
    main()
