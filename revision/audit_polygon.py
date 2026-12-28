"""Augment the frozen paired audit with identity counts and cone sensitivity."""
import argparse
import collections
import gzip
import json
from pathlib import Path

from .audit_qps import put_json
from .polygon import verify, schedule
from .provenance import need

def report(stress,data):
    summary=verify(stress,data)
    cells=collections.defaultdict(set)
    with gzip.open(data/'calls.jsonl.gz','rt') as f:
        for (i,n,k,s),line in zip(schedule(),f,strict=True):
            row=json.loads(line)
            if i>=0 and row['found'] and 'x' in row['vectors']:
                cells[n,k,s].add(row['vectors']['x'])
    for r in summary['cells']:
        r['distinct_vectors']=len(cells[r['case'],r['form'],r['solver']])
    # A cell maximum over all calls is also an upper bound on the subset
    # that passed the objective and residual tests. State this explicitly.
    for mode in summary['by_mode']:
        bounds=[r['max_cone_excess_N'] for r in summary['cells'] if
                r['form']==mode and r['quality']]
        summary['by_mode'][mode]['upper_bound_for_screened_N']=max(bounds,default=None)
    return summary

if __name__=='__main__':
    ap=argparse.ArgumentParser(description=__doc__)
    ap.add_argument('--stress-data',type=Path,required=True)
    ap.add_argument('--verify',type=Path,required=True)
    ap.add_argument('--out',type=Path,required=True)
    args=ap.parse_args()
    need(__debug__,'use assertions')
    summary=report(args.stress_data,args.verify)
    put_json(args.out,summary)
    print('Verified',summary['attempts'],'paired polygon attempts')
