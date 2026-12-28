"""Inspect which primaries survived the online gate but missed the offline objective test.

Reuses the complete mixed-stream audit and then groups measured outcomes by
the delivered task. A repeated vector is one numerical outcome, however
many times the timed path produced it.
"""
import argparse
from collections import Counter, defaultdict
import gzip
import json
from pathlib import Path

import numpy as np

from . import mixed
from .audit_qps import assessment, put_json
from .provenance import need


def inspect(stress, stream, summary):
    data, _ = mixed.pool(stress)
    need(summary['measured'] == 40000 and summary['warmup'] == 400, 'partial stream')
    buckets = {s: Counter() for s in mixed.SOLVERS}
    rejected = defaultdict(Counter)
    misses = {}
    with np.load(stream/'vectors.npz', allow_pickle=False) as f:
        arrays = {k: f[k] for k in f.files}

    with gzip.open(stream/'stream.jsonl.gz', 'rt') as f:
        for (i,n,s), line in zip(mixed.schedule(), f, strict=True):
            row = json.loads(line)
            need((i,n,s) == (row['i'],row['case'],row['solver']), 'stream mismatch')
            if i < 0:
                continue
            use_backup = 'backup' in row
            need(use_backup != row['accepted'], 'backup selection')
            arm = 'backup' if use_backup else 'primary'
            task = row.get('backup', n)
            ok = row.get('backup_valid', row['accepted'])
            if not ok:
                buckets[s]['online_reject'] += 1
                continue
            vector = row['u'] if use_backup else row['x']
            x = arrays[vector]
            d = data[task]
            need(task != mixed.FAULT and x.shape == d['q'].shape, 'invalid task or vector')
            a = assessment(d,x)
            need(a['primal'] <= 1.e-7, 'gate accepted excessive residual')
            if a['eligible']:
                buckets[s][arm + '_qualified'] += 1
                if row['total_ns'] <= 1_000_000:
                    buckets[s][arm + '_on_time'] += 1
            else:
                buckets[s][arm + '_objective_miss'] += 1
                key = (s,arm,task,vector)
                rejected[key]['count'] += 1
                rejected[key]['late'] += int(row['total_ns'] > 1_000_000)
                if key not in misses:
                    gap = float(.5*x @ (d['P'] @ x) + d['q'] @ x) - d['ref']['f']
                    need(a['distance'] > 1.e-6, 'wrong miss')
                    misses[key] = dict(solver=s, route=arm, task=task, digest=vector,
                                       signed_gap=gap, V=a['primal'], D=a['distance'],
                                       max_force_error_N=a['force'])
    for s,c in buckets.items():
        ref = summary['rows'][s]['all']
        need(c['primary_qualified'] == ref['primary_quality'], 'primary count')
        need(c['primary_objective_miss'] == ref['accepted_but_outside_screen'], 'miss count')
        need(c['primary_qualified'] + c['backup_qualified'] == ref['delivered'], 'delivery count')
        need(c['primary_on_time'] + c['backup_on_time'] == ref['delivered_in_budget'], 'deadline count')
        need(c['primary_qualified'] + c['backup_qualified'] + c['primary_objective_miss'] +
             c['backup_objective_miss'] + c['online_reject'] == 10000, 'missing row')
    return dict(rows=buckets, distinct_misses=[dict(**misses[k], **rejected[k]) for k in sorted(misses)])


if __name__ == '__main__':
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--stress-data', type=Path, required=True)
    p.add_argument('--stream', type=Path, required=True)
    p.add_argument('--out', type=Path, required=True)
    a = p.parse_args()
    totals = mixed.verify(a.stress_data,a.stream)
    put_json(a.out, inspect(a.stress_data,a.stream,totals))
