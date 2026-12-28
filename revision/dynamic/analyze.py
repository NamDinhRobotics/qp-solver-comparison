"""Audit complete jobs, then aggregate runs without treating adjacent steps as IID."""
from collections import Counter, defaultdict
import argparse
import csv
import json
import random
from pathlib import Path
from statistics import median

from .audit import APIS, CORE, FORMS, checksum, expected_legs, guard_record, verify
from .sequence import SETTINGS, need


def med(xs):
    values = [x for x in xs if x is not None]
    return median(values) if values else None


def worst(xs):
    return max((x for x in xs if x is not None), default=None)


def good(row):
    return row['success'] and row['metrics']['primal_cost_pass']


def ms(rows):
    return [row['ns']/1.e6 for row in rows if row['ns'] is not None]


def count_changes(refs):
    initial = [r for r in refs if r['t'] == 0]
    updates = [r for r in refs if r['t'] > 0]
    return dict(steps=len(refs), seeds=len(initial), switches=sum(r['switch'] for r in refs),
                friction=sum(bool(r['friction']) for r in refs),
                upper=sum(bool(r['upper']) for r in refs), lower=sum(bool(r['lower']) for r in refs),
                both=sum(bool(r['friction'] and r['upper']) for r in refs),
                first_both=sum(bool(r['first_friction'] and r['first_upper']) for r in refs),
                interior_stance=sum(r['active'] == 0 for r in refs),
                med_active=med(r['active'] for r in refs),
                updates=len(updates),
                changes=sum(r['changed'] > 0 for r in updates),
                med_changes=med(r['changed'] for r in updates),
                med_shifted_changes=med(r['shifted_change'] for r in updates),
                med_relative_q_step=med(r['relative_q_change'] for r in updates),
                max_KKT=max(max(r['residual'].values()) for r in refs),
                max_driver_error_N=max(r['trajectory_action_error_N'] for r in refs))


def path_stats(entries):
    rows = [r for job in entries for r in job['attempts']]
    passes = sum(good(r) for r in rows)
    warmups = [x['warmup'] for x in entries]
    times = ms(rows)
    cold = ms([x['attempts'][0] for x in entries])
    updates = ms([r for r in rows if r['t']])
    diagnostics = [r['metrics'] for r in rows if r['success']]
    record = dict(n=len(rows), success=sum(r['success'] for r in rows),
                  passes=passes, priming=len(warmups),
                  priming_failed=sum(not r['success'] for r in warmups),
                  setups=sum(r['setup'] for r in rows),
                  guesses=sum(r['supplied_guess'] for r in rows),
                  median_iters=med(r['iterations'] for r in rows),
                  median_ms=med(times), max_ms=worst(times),
                  update_median_ms=med(updates), first_median_ms=med(cold),
                  above30_ms=sum(t > 30 for t in times) if times else None,
                  failed_or_above30_ms=sum((not good(r)) or r['ns'] > 30000000
                                           for r in rows) if times else None,
                  statuses=json.dumps(dict(sorted(Counter(r['status'] for r in rows).items()))))
    for key in ('relative_cost_distance', 'relative_tracking_distance', 'violation_N',
                'eq_inf', 'relative_primal', 'swing_N', 'first_error_N', 'all_error_N',
                'stationarity_inf', 'complementarity_inf', 'dual_violation'):
        record['max_'+key] = worst(r.get(key) for r in diagnostics)
    record['median_first_error_N'] = med(r['first_error_N'] for r in diagnostics)
    return record


def conditions(scenario):
    tests = {'updates': lambda r: True,
             'unchanged': lambda r: r['changed'] == 0,
             'changed': lambda r: r['changed'] > 0}
    if scenario == 'trot':
        tests.update({k: (lambda r, k=k: r['window'] == k)
                      for k in ('before', 'at', 'after', 'other')})
    if scenario == 'stress':
        tests.update(jump=lambda r: r['command_jump'],
                     between=lambda r: not r['command_jump'])
    return tests


def contrasts(api, scenario):
    if api == 'osqp_generic':
        return [('cold', 'guess')]
    return [('cold', 'reset'), ('reset', 'warm')] + (
        [('reset', 'restart'), ('restart', 'warm')] if scenario == 'trot' else [])


def check_schedule(m, records):
    """Check recorded randomization and that no prime uses previous state."""
    scenario = m['scenario']
    seed = 100000 + m['run']*1000 + m['N']*10 + list(SETTINGS).index(scenario)
    jobs = [[f, a, leg] for f in FORMS for a in ('daqp', 'proxqp', 'osqp', 'osqp_generic')
            for leg in expected_legs(scenario, a)]
    random.Random(seed).shuffle(jobs)
    need(seed == m['order_seed'] and jobs == m['policy_order'], 'unexpected path order')
    for key in map(tuple, jobs):
        prime = records[key]['warmup']
        need(prime['t'] == 0 and prime['setup'] and not prime['supplied_guess'],
             'state carried into priming call')


def ratio(jobs, numerator, denominator, test, *, verified=False):
    # Separate medians on identical step indices, first within a replay, then
    # across seeds. Never delete a slow or failed call before computing time.
    ratios = []
    numerator_ms, denominator_ms = [], []
    selected_n, selected_d = [], []
    path_valid = []
    missed = []
    for seed, refs, records in jobs:
        indices = [r['t'] for r in refs if r['t'] and test(r)]
        left, right = records[numerator], records[denominator]
        if not indices:
            missed.append(seed)
            continue
        path_valid.append(all(e['warmup']['success'] and all(map(good, e['attempts']))
                              for e in (left, right)))
        l = [left['attempts'][i] for i in indices]
        r = [right['attempts'][i] for i in indices]
        selected_n.extend(l)
        selected_d.extend(r)
        if ms(l):
            a, b = med(ms(l)), med(ms(r))
            ratios.append(a / b)
            numerator_ms.append(a)
            denominator_ms.append(b)
    if not selected_n:
        return None
    valid = (verified and sorted(seed for seed, _, _ in jobs) == [0, 1, 2] and
             len(ratios) == 3 and not missed and all(path_valid))
    value = med(ratios)
    result = dict(window='',
                  numerator=numerator[-1], denominator=denominator[-1],
                  steps=len(selected_n), n_seeds=len(path_valid),
                  n_seeds_without_event=len(missed), n_clean_seeds=sum(path_valid),
                  num_solved=sum(r['success'] for r in selected_n),
                  den_solved=sum(r['success'] for r in selected_d),
                  num_pass=sum(map(good, selected_n)),
                  den_pass=sum(map(good, selected_d)),
                  num_setups=sum(r['setup'] for r in selected_n),
                  den_setups=sum(r['setup'] for r in selected_d),
                  num_med_iterations=med(r['iterations'] for r in selected_n),
                  den_med_iterations=med(r['iterations'] for r in selected_d),
                  num_med_ms=med(numerator_ms), den_med_ms=med(denominator_ms),
                  elapsed_ratio=value, min_seed_ratio=min(ratios, default=None),
                  max_seed_ratio=max(ratios, default=None),
                  qualified_ratio=value if valid else None,
                  num_above30_ms=sum(t > 30. for t in ms(selected_n)) if ratios else None,
                  den_above30_ms=sum(t > 30. for t in ms(selected_d)) if ratios else None,
                  num_max_first_error_N=worst(r['metrics']['first_error_N']
                                              for r in selected_n if r['success']),
                  den_max_first_error_N=worst(r['metrics']['first_error_N']
                                              for r in selected_d if r['success']))
    return result


def csvfile(path, rows):
    need(rows, f'empty table {path.name}')
    with path.open('x', newline='') as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)


def analyze(roots, out, partial=False, portable=False):
    out.mkdir(parents=True, exist_ok=False)
    groups = defaultdict(list)
    conditions_seen = set()
    jobs = []
    events = []
    sources = set()
    for root in roots:
        print('auditing', root, flush=True)
        m, refs, parsed, exact = verify(root, portable=portable)
        check_schedule(m, parsed)
        stamp = (m['scenario'], m['N'], m['run'])
        need(stamp not in conditions_seen, f'duplicate job {stamp}')
        conditions_seen.add(stamp)
        groups[stamp[:2]].append((m['run'], refs, parsed))
        sources.add(json.dumps([m['versions'], m['timed'], m['smoke'], m['pacing'],
                                {k: m['source'][k] for k in CORE}], sort_keys=True))
        jobs.append(dict(scenario=m['scenario'], N=m['N'], run=m['run'], model_exact=exact,
                         guard=guard_record(root, m),
                         manifest_sha256=checksum(root/'manifest.json'),
                         source_sha256=m['source'], sequence_sha256=m['sequence_sha256']))
        for key, p in parsed.items():
            for phase, rows in (('priming', [p['warmup']]), ('measured', p['attempts'])):
                for r in rows:
                    if r['success'] and (phase == 'priming' or good(r)):
                        continue
                    events.append(dict(scenario=m['scenario'], N=m['N'], run=m['run'],
                                       form=key[0], api=key[1], leg=key[2],
                                       phase=phase, t=r['t'],
                                       category='accuracy' if r['success'] else 'solver',
                                       status=r['status'], error=r['error'], ns=r['ns'],
                                       switch=refs[r['t']]['switch'],
                                       window=refs[r['t']]['window']))
    need(len(sources) == 1, 'mixed campaign, platform, pacing, solver version, or core source')
    versions, timed, smoke, pacing, core = json.loads(next(iter(sources)))
    complete = (timed and not smoke and
                conditions_seen == {(s, n, r) for s in SETTINGS for n in (10, 20, 30, 40)
                                    for r in range(3)})
    need(complete or partial, 'require 36 full jobs, or use --partial for diagnostics')
    guarded = all(j['guard']['verified'] for j in jobs)
    coverage, paths, ratios, by_seed, by_window = [], [], [], [], []
    for (scenario, N), group in sorted(groups.items()):
        group.sort(key=lambda job: job[0])
        case = dict(scenario=scenario, N=N)
        coverage.append(dict(**case, **count_changes([r for _, refs, _ in group for r in refs])))
        for win, pred in conditions(scenario).items():
            selected = [r for _, refs, _ in group for r in refs if r['t'] and pred(r)]
            if selected:
                by_window.append(dict(**case, window=win, n=len(selected),
                                      support_switches=sum(r['switch'] for r in selected),
                                      tight_changes=sum(r['changed'] > 0 for r in selected),
                                      median_changed_rows=med(r['changed'] for r in selected),
                                      median_shifted=med(r['shifted_change'] for r in selected)))
        for form in FORMS:
            for api in APIS:
                cell = dict(**case, form=form, api=api)
                for leg in expected_legs(scenario, api):
                    entries = [records[form, api, leg] for _, _, records in group]
                    paths.append(dict(**cell, leg=leg, **path_stats(entries)))
                    for (seed, _, _), item in zip(group, entries):
                        by_seed.append(dict(**cell, leg=leg, run=seed, **path_stats([item])))
                for a, b in contrasts(api, scenario):
                    for window, predicate in conditions(scenario).items():
                        values = ratio(group, (form, api, a), (form, api, b), predicate,
                                       verified=complete and guarded)
                        if values is not None:
                            values['window'] = window
                            ratios.append(dict(**cell, **values))
    aggregate = dict(attempts=sum(p['n'] for p in paths),
                     successful=sum(p['success'] for p in paths),
                     passing=sum(p['passes'] for p in paths),
                     priming=sum(p['priming'] for p in paths),
                     priming_failed=sum(p['priming_failed'] for p in paths))
    need(aggregate['attempts'] - aggregate['passing'] + aggregate['priming_failed'] ==
         len(events), 'event ledger mismatch')
    if complete:
        need(aggregate['attempts'] == 51840 and aggregate['priming'] == 864,
             'incomplete rehearsal count')
    outdata = dict(complete=complete, timed=timed, smoke=smoke, versions=versions,
                   pacing=pacing,
                   all_guards_verified=guarded, windows=by_window,
                   measurement_source=core, jobs=jobs, totals=aggregate,
                   coverage=coverage, paths=paths, ratios=ratios)
    for fn, rows in [('coverage', coverage), ('paths', paths), ('ratios', ratios), ('windows', by_window),
                     ('by_seed', by_seed), ('updates', [r for r in ratios if r['window'] == 'updates'])]:
        csvfile(out/(fn + '.csv'), rows)
    with (out/'events.jsonl').open('x') as f:
        for event in events:
            f.write(json.dumps(event, allow_nan=False) + '\n')
    with (out/'summary.json').open('x') as f:
        json.dump(outdata, f, allow_nan=False, separators=(',', ':'))
        f.write('\n')
    with (out/'SHA256SUMS').open('x') as f:
        for path in sorted(out.iterdir()):
            if path.name != 'SHA256SUMS':
                f.write(checksum(path) + '  ' + path.name + '\n')
    print('complete', complete, aggregate)
    return outdata


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('jobs', nargs='+', type=Path,
                        help='explicit paths selected by external idle guard')
    parser.add_argument('--out', required=True, type=Path)
    parser.add_argument('--portable', action='store_true',
                        help='allow model fingerprint drift, still rescore every solution')
    parser.add_argument('--partial', action='store_true',
                        help='allow incomplete, smoke, or functional checks, flagged as incomplete')
    args = parser.parse_args()
    analyze(args.jobs, args.out, partial=args.partial, portable=args.portable)


if __name__ == '__main__':
    main()
