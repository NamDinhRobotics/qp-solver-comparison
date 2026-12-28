"""Stream the public validation archive, check its digest, compare force vectors.

Read only. The numerical experiment uses the existing validation cohort and
never extracts files or writes to the historical study directory.
"""
import argparse
import collections
import gzip
import hashlib
import json
import math
import statistics
import sys
import tarfile
from pathlib import Path

SHA='43a47a2f5aad4a75f0876279ab941126768d421df1e209cbd5f20516e1a5ece6'

class Reader:
    def __init__(self,stream):
        self.src=stream
        self.sha=hashlib.sha256()
        self.n=0
    def read(self,k=-1):
        data=self.src.read(k)
        self.sha.update(data)
        self.n+=len(data)
        return data

def passed(r):
    return (r['status']=='ok' and r['integrity'] and len(r['attempts'])==7
            and all(x['cost_distance']<=1e-6 and max(x['rel_ineq_violation'] or 0,
                    x['rel_eq_violation'] or 0)<=1e-7 for x in r['attempts']))

def median(r):
    return statistics.median(row['ms'] for row in r['attempts'])

def diff(name,a,b,n,case):
    delta=[]
    first=[]
    for x,y in zip(a['attempts'],b['attempts'],strict=True):
        u=a['vectors'][x['vector']][-12*n:]
        v=b['vectors'][y['vector']]
        assert len(u)==len(v)==12*n
        dist=[abs(l-r) for l,r in zip(u,v,strict=True)]
        assert all(math.isfinite(t) for t in dist)
        delta.append(max(dist))
        first.append(max(dist[:12]))
    return dict(solver=name,cell=list(case),all_max=max(delta),first_max=max(first),
                pair=[a['solver'],b['solver']],reps=len(delta))

def main():
    p=argparse.ArgumentParser()
    p.add_argument('--out',required=True,type=Path)
    args=p.parse_args()
    reader=Reader(sys.stdin.buffer)
    cells=collections.defaultdict(list)
    seen=set()
    tails={}
    kkt=0.
    with tarfile.open(fileobj=reader,mode='r|gz') as tar:
        for f in tar:
            if f.name.endswith('/data/srbd_mpc_condensed_N40.json') and '/hot-0/' in '/'+f.name:
                for r in json.load(tar.extractfile(f)):
                    if r['solver'].startswith('qpOASES'):
                        t=[w['ms'] for w in r['attempts']]
                        assert len(t)==100
                        tails[r['solver']]=dict(n=len(t),median=statistics.median(t),
                             p99=sorted(t)[98],maximum=max(t),over30=sum(x>30 for x in t))
            if '/crossover_sensitivity/n' not in f.name or not f.name.endswith('.json.gz'):
                continue
            q=json.loads(gzip.decompress(tar.extractfile(f).read()))
            n=q['horizon']
            key=(q['run'],n,q['seed'])
            assert key not in seen
            seen.add(key)
            kkt=max(kkt,max(q['reference']['kkt_residuals'].values()))
            a,b=[{r['solver']:r for r in q['records'] if r['form']==form and passed(r)}
                  for form in ('sparse','condensed')]
            for name in sorted(set(a)&set(b)):
                cells[name].append(diff(name,a[name],b[name],n,key))
            tag='fastest-screened'
            cells[tag].append(diff(tag,min(a.values(),key=median),min(b.values(),key=median),n,key))
    while reader.read(65536):
        pass
    assert reader.sha.hexdigest()==SHA and reader.n==164073005
    assert len(seen)==255 and len(tails)==4
    rows={}
    for name,values in sorted(cells.items()):
        worst=max(values,key=lambda r:r['all_max'])
        rows[name]=dict(cells=len(values),pairs=sum(v['reps'] for v in values),
                        largest=worst['all_max'],first=max(v['first_max'] for v in values),
                        worst=worst,under_001N=sum(v['all_max']<=.01 for v in values))
    report=dict(sha256=SHA,reference_kkt_max=kkt,cells=len(seen),rows=rows,hot=tails)
    with args.out.open('x') as f:
        json.dump(report,f,indent=2,sort_keys=True,allow_nan=False)
        f.write('\n')
    for name,r in rows.items():
        print(name,r['cells'],r['largest'],r['first'])

if __name__=='__main__':
    main()
