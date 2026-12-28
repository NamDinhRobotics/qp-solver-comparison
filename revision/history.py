"""Describe unused recording attempts. No excluded solver outputs enter the article."""
import argparse
from collections import Counter
import csv
from pathlib import Path
import json
import re

from .check_guard import valid, t
from .provenance import ROOT, RAW, need, plan, read, sha, items, trial

# Trial selection is by monitor state and CPU assignment, never measured timing ranks.
OTHER = {'check-native-01':'smoke', 'check-native-02':'smoke',
         'functional-02':'tests', 'dyn-0-10-02':'different CPU in pilot'}
ORIGINAL = ROOT/'results/unused-monitors.json'

def capture(root, out):
    active = {x for key in RAW for x in items(plan()[key])
              if (root/x/'accepted.txt').exists()}
    retained = {trial(root/x).parent for x in active}
    extras = {}
    for d in sorted(root.glob('*/try-*/begin.json')):
        attempt = d.parent
        if attempt in retained:
            continue
        if not (attempt/'decision.json').is_file():
            raise ValueError('unfinished trial ' + str(attempt))
        name = attempt.relative_to(root).as_posix()
        metadata = read(attempt/'decision.json')
        start = read(d)
        need(start['state']=='waiting' and all(k=='state' or metadata[k]==v
             for k,v in start.items()),'inconsistent initial metadata')
        with (attempt/'load.csv').open() as f:
            rows = list(csv.DictReader(f))
        signature = {p:sha(attempt/p) for p in ('begin.json','decision.json','load.csv')}
        metadata.pop('source')
        extras[name] = dict(metadata=metadata, rows=rows, digests=signature,
            guard_sha256=start['source']['revision/guard.py'])
    report = inspect(extras)
    with out.open('x') as f:
        json.dump(extras,f,separators=(',',':'),allow_nan=False)
        f.write('\n')
    return report

def inspect(extras, selected=()):
    guard_hashes = {sha(ROOT/'guard.py'),sha(ROOT/'recording_sources/stress-01/guard.py.txt')}
    entries = []
    spans = []
    for name,trial_log in extras.items():
        need(re.fullmatch(r'[a-z0-9-]+/try-[0-9]{2}',name), 'unexpected trial name')
        need(trial_log['guard_sha256'] in guard_hashes,'unknown monitor source')
        digests = trial_log['digests']
        need(set(digests)=={'begin.json','decision.json','load.csv'} and
             all(re.fullmatch('[a-f0-9]{64}',digest) for digest in digests.values()),'missing digest')
        rows = trial_log['rows']
        meta = trial_log['metadata']
        base = name.split('/')[0]
        waiting = [r for r in rows if r['phase']=='wait']
        measured = [r for r in rows if r['phase']=='measure']
        need(waiting+measured==rows,'invalid phase order')
        need(all(t(a['utc'])<t(b['utc']) for a,b in zip(rows,rows[1:])),'inverted record')
        need(t(meta['started'])<=t(meta['ended']) and (not rows or
             t(meta['started'])<t(rows[0]['utc'])<=t(rows[-1]['utc'])<=t(meta['ended'])),
             'incorrect wall clock')
        if not measured:
            need(meta['exit_code']==1 and meta['state']=='excluded','invalid early exit')
            reason = 'ended before launch' if 'launch' not in meta else 'ended at dispatch'
            if 'launch' in meta:
                need(len(waiting)>=24 and all(valid(r,True) for r in waiting[-24:]) and
                     t(waiting[-1]['utc'])<=t(meta['launch'])<=t(meta['ended']), 'bad dispatch')
        else:
            need(len(waiting)>=24 and all(valid(r,True) for r in waiting[-24:]) and
                 measured and t(waiting[-1]['utc'])<=t(meta['launch'])<=t(measured[0]['utc']),
                 'unsatisfied idle requirement')
            if meta['state']=='eligible':
                need(base in OTHER and meta['exit_code']==0 and all(valid(r,False) for r in measured),
                     'unclassified eligible trial')
                reason = OTHER[base]
            else:
                need(meta['state']=='excluded' and meta['exit_code']==75 and
                     all(valid(r,False) for r in measured[:-1]) and
                     not valid(measured[-1],False) and int(measured[-1]['valid'])==0,
                     'unclassified exclusion')
                reason = ('temperature cutoff' if int(measured[-1]['temp_mC'])>=90000
                          else 'other monitor cutoff')
            spans.append((t(meta['launch']),t(meta['ended'])))
        entries.append(dict(trial=name,state=meta['state'],reason=reason,cpu=meta['cpu'],
                   launch=meta.get('launch'),end=meta['ended'],samples=len(measured),
                   peak_C=max((int(r['temp_mC'])/1000 for r in measured),default=None)))
    spans.extend((t(row['launch']),t(row['end'])) for row in selected)
    spans.sort()
    need(all(a[1]<=b[0] for a,b in zip(spans,spans[1:])), 'monitor intervals intersect')
    return dict(counts=dict(Counter(e['reason'] for e in entries)),trials=entries)

if __name__=='__main__':
    cli=argparse.ArgumentParser(description=__doc__)
    cli.add_argument('--capture',type=Path,help='original full working tree with unused trials')
    cli.add_argument('--out',type=Path)
    a=cli.parse_args()
    if a.capture:
        if not a.out:
            cli.error('capture requires an output filename')
        v=capture(a.capture,a.out)
    else:
        v=inspect(read(ORIGINAL))
        if a.out:
            with a.out.open('x') as f:
                json.dump(v,f,indent=2)
                f.write('\n')
    print(v['counts'])
