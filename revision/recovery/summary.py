"""Median ratios over matching indices. Never drop slow or failed attempts."""
from collections import Counter, defaultdict
from statistics import median

from revision.dynamic.analyze import conditions
from revision.dynamic.sequence import need
from .protocol import CONFIG


def med(xs):
    return median(xs) if xs else None


def counts(events):
    retried = [e for e in events if len(e['attempts']) == 2]
    first = [e['attempts'][0] for e in events]
    retry = [e['attempts'][1] for e in retried]
    timed = [e for e in events if e['total_ns'] is not None]
    deadline = CONFIG['deadline_ns']
    late = sum(e['total_ns'] > deadline for e in timed)
    on_time = sum(e['quality'] and e['total_ns'] <= deadline for e in timed)
    elapsed = [e['total_ns']/1.e6 for e in timed]
    errors = [e['metrics'] for e in events if e['online']]
    return dict(groups=len(events), calls=len(first)+len(retry),
                first_status=dict(Counter(c['status'] or 'exception' for c in first)),
                first_setup=sum(c['setup'] for c in first),
                first_decision=dict(Counter(c['reason'] for c in first)),
                retries=len(retried), retry_status=dict(Counter(c['status'] or 'exception'
                                                               for c in retry)),
                retry_decision=dict(Counter(c['reason'] for c in retry)),
                retry_online=sum(e['online'] for e in retried),
                retry_quality=sum(e['quality'] for e in retried),
                online=sum(e['online'] for e in events),
                quality=sum(e['quality'] for e in events),
                offline_rejections=sum(e['online'] and not e['quality'] for e in events),
                late=late if timed else None, on_time_quality=on_time if timed else None,
                missed_or_unusable=len(events)-on_time if timed else None,
                median_ms=med(elapsed), max_ms=max(elapsed, default=None),
                median_retry_group_ms=med([e['total_ns']/1.e6 for e in retried
                                           if e['total_ns'] is not None]),
                max_first_error_N=max((m['first_error_N'] for m in errors), default=None),
                max_primal=max((m['relative_primal'] for m in errors), default=None),
                max_cost_distance=max((m['relative_cost_distance'] for m in errors), default=None))


def summarize(events, publishable):
    by_case = defaultdict(lambda: defaultdict(lambda: defaultdict(list)))
    for e in events:
        by_case[e['scenario'], e['N'], e['form']][e['run']][e['leg']].append(e)
    pairs = []
    for (s, n, form), seeds in sorted(by_case.items()):
        for window, pick in conditions(s).items():
            pooled = {'reset': [], 'warm': []}
            stats = []
            for seed, paths in sorted(seeds.items()):
                valid = all(e['quality'] for arm in paths.values() for e in arm)
                legs = {}
                for leg in pooled:
                    rows = [e for e in paths[leg] if e['index'] > 0 and pick(
                        dict(changed=e['changed'], window=e['window'], command_jump=e['jump']))]
                    pooled[leg].extend(rows)
                    legs[leg] = rows
                need([e['index'] for e in legs['reset']] == [e['index'] for e in legs['warm']],
                     'unpaired indices')
                a, b = counts(legs['reset']), counts(legs['warm'])
                ratio = a['median_ms']/b['median_ms'] if b['median_ms'] is not None else None
                stats.append(dict(seed=seed, complete_path=valid, reset=a, warm=b,
                                  elapsed_ratio=ratio))
            if not pooled['reset']:
                continue
            ratios = [t['elapsed_ratio'] for t in stats if t['elapsed_ratio'] is not None]
            eligible = (publishable and len(ratios) == 3 and
                        all(t['complete_path'] for t in stats))
            pairs.append(dict(scenario=s, N=n, form=form, window=window, seeds=stats,
                         updates_per_arm=len(pooled['reset']), eligible=eligible,
                         reset=counts(pooled['reset']), warm=counts(pooled['warm']),
                         elapsed_ratio=med(ratios), qualified_ratio=med(ratios) if eligible else None,
                         qualified_range=[min(ratios), max(ratios)] if eligible else None))
    totals = {name: counts([r for r in events if sign(r['index'])])
              for name, sign in [('warmups', lambda t: t < 0), ('initial', lambda t: t == 0),
                                 ('updates', lambda t: t > 0)]}
    return totals, pairs
