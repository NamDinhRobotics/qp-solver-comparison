"""Verify complete recovery blocks, guard logs, matched inputs and offline quality."""
import argparse
from revision.runtime_checks import blas_inventory
import gzip
import json
from itertools import product
from pathlib import Path

from revision import check_guard
from revision.dynamic.audit import checksum
from revision.dynamic.sequence import need
from supplementary.common import save
from .protocol import HORIZONS, SCENARIOS, case_name
from .summary import summarize
from .verify import load, verify_block, verify_case


def data_root(root):
    selected = root/'accepted.txt'
    if selected.is_file():
        trial = selected.read_text().strip()
        need(trial.startswith('try-') and trial[4:].isdigit(), 'invalid trial label')
        return root/trial/'data'
    return root


def primary_cases(roots):
    files = {}
    for root in roots:
        data = data_root(root)
        selected = [data/'manifest.json'] if (data/'manifest.json').is_file() else sorted(
            data.glob('*/manifest.json'))
        need(selected, 'no primary dynamic jobs in ' + str(data))
        for path in selected:
            p = load(path)
            if p['scenario'] == 'baseline':
                continue
            key = case_name(p['run'], p['scenario'], p['N'])
            need(key not in files and p['scenario'] in SCENARIOS, 'duplicate or invalid primary')
            files[key] = path.parent
    return files


def guard_root(data, source):
    data = data.resolve()
    trial = data.parent
    root = trial.parent
    need(data_root(root).resolve() == data, 'unselected recording')
    decision = load(trial/'decision.json')
    need(decision['cpu'] == 12 and decision['paced'] == '1' and
         all(decision['source'].get(f) == sha for f, sha in source.items()
             if f.startswith('revision/')), 'wrong CPU, pacing or guarded source')
    return root


def audit(roots, primary, out, partial=False, portable=False):
    need(__debug__, 'the shared guard verifier requires assertions enabled')
    originals = primary_cases(primary)
    guards, seen = set(), set()
    jobs, events, blocks = [], [], []
    profile = None
    for path in roots:
        data = data_root(path)
        meta = verify_block(data)
        timed = meta['timed']
        settings = {k:meta[k] for k in ('timed','smoke','steps','configuration','pacing',
                                         'versions','blas','source')}
        settings['blas'] = blas_inventory(settings['blas'])
        if profile is None:
            profile = settings
        need(settings == profile, 'different acquisition environments or protocols')
        if timed:
            guards.add(guard_root(data, meta['source']))
        blocks.append(dict(run=meta['run'], horizons=meta['horizons'],
                           manifest=checksum(data/'recovery.json')))
        for key in meta['cases']:
            need(key not in seen, 'duplicate recovery case')
            seen.add(key)
            matched = originals.get(key)
            need(matched is not None or (partial and not timed and not originals),
                 'missing primary case ' + key)
            if timed:
                p = load(matched/'manifest.json')
                source = {'revision/dynamic/'+f:p['source'][f]
                          for f in ('sequence.py', 'adapters.py', 'scoring.py', '__main__.py')}
                guards.add(guard_root(matched.parent, source))
            case, rows = verify_case(data/key, meta, matched, portable)
            jobs.append(case)
            events.extend(rows)
    need(profile is not None, 'no blocks')
    full = {case_name(r,s,n) for r,s,n in product(range(3), SCENARIOS, HORIZONS)}
    complete = seen == full and seen == set(originals) and not profile['smoke']
    need(partial or (complete and profile['timed']), 'require three paired guarded runs')
    logs = check_guard.campaign(guards) if guards else None
    if logs:
        for entry in logs['runs']:
            root = next(g for g in guards if g.name == entry['folder'] and
                        load(data_root(g).parent/'decision.json')['launch'] == entry['launch'])
            trial = data_root(root).parent
            entry.update(decision_sha256=checksum(trial/'decision.json'),
                         load_sha256=checksum(trial/'load.csv'))
    offer = complete and not partial and profile['timed']
    totals, pairs = summarize(events, offer)
    if offer:
        need([totals[k]['groups'] for k in ('warmups','initial','updates')] == [96,96,5664]
             and sum(r['window']=='updates' for r in pairs) == 16, 'coverage error')
    out.mkdir(parents=True, exist_ok=False)
    name = 'steps.jsonl.gz'
    with (out/name).open('xb') as fd, gzip.GzipFile(fileobj=fd, mode='wb', mtime=0) as raw:
        for r in events:
            raw.write((json.dumps(r, allow_nan=False, separators=(',', ':'))+'\n').encode())
    result = dict(schema=1, complete=complete, combined_timing=offer, portable=portable,
                  profile=profile, guards=logs, blocks=blocks, cases=jobs, totals=totals,
                  ratios=pairs, steps_sha256=checksum(out/name))
    save(out/'summary.json', result)
    return result


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('roots', type=Path, nargs='+', help='recovery guard roots or data directories')
    p.add_argument('--primary', type=Path, nargs='+', default=[], help='matched dynamic guard roots')
    p.add_argument('--partial', action='store_true', help='audit subset without qualified ratios')
    p.add_argument('--portable', action='store_true', help='allow local BLAS roundoff in model rebuild')
    p.add_argument('--out', type=Path, required=True)
    a = p.parse_args()
    result = audit(a.roots, a.primary, a.out, a.partial, a.portable)
    print(len(result['cases']), 'verified cases,', result['totals']['updates']['groups'],
          'updates,', result['totals']['updates']['retries'], 'retries,',
          sum(r['eligible'] for r in result['ratios'] if r['window']=='updates'),
          'eligible overall ratios')


if __name__ == '__main__':
    main()
