"""Offline verification of all primary/dropped vector records and redisplay of timings."""
from pathlib import Path
import argparse, collections, gzip, hashlib, json, math
import numpy as np
from .audit_qps import KEYS, residuals, norm, assessment, put_json

def verify(folder):
    receipt=json.loads((folder/'receipt.json').read_text())
    assert set(receipt)=={'design.json','instances.npz','calls.jsonl.gz','solutions.npz'}
    for name,digest in receipt.items():
        assert hashlib.sha256((folder/name).read_bytes()).hexdigest()==digest
    info=json.loads((folder/'design.json').read_text())
    assert info['repeats']==100 and info['warmup']==3 and len(info['solvers'])==11
    pool=info['instances']
    tab={}
    with np.load(folder/'instances.npz',allow_pickle=False) as inp:
        for case,d in pool.items():
            d.update({k:inp[case+'_'+k] for k in KEYS})
            P,q,G,h,A,b=[d[k] for k in KEYS]
            assert np.array_equal(P,np.diag(P.diagonal())) and P.diagonal().min()>0
            if 'ref' in d:
                ref=d['ref']
                x,y,z=[np.array(ref[k]) for k in ('x','y','z')]
                err=residuals(d,x,y,z)
                assert max(err.values())<=1e-8
                assert abs(.5*x@(P@x)+q@x-ref['f'])<1e-8
                assert abs(.5*np.sum(q*q/P.diagonal())-ref['constant'])<1e-8
                active=np.flatnonzero(abs(G@x-h)<=1e-7)
                assert np.array_equal(active,ref['active'])
                row=dict(kkt=err,active=active.tolist(),f=ref['f'],constant=ref['constant'])
                if 'meta' in d:
                    f=len(d['meta']['feet'])*6
                    row.update(friction=[int(i) for i in active if i<f and i%6<4],
                               torque=[int(i) for i in active if f<=i<f+24],
                               force_normal_sum=float(x[20::3].sum()),
                               position_accel=x[:3].tolist(),limits=d['meta']['limits_Nm'],
                               min_multiplier=ref['min_multiplier'])
                    if case.endswith('_push'):
                        assert row['torque'] and row['friction'] and row['min_multiplier']>1e-8
                tab[case]=row
            else:
                ray=d['infeasible']
                y,z=map(np.array,(ray['y'],ray['z']))
                assert z.min()>=0 and norm(A.T@y+G.T@z)<1e-12 and b@y+h@z<0
                tab[case]={'infeasible_gap':float(b@y+h@z)}
    with np.load(folder/'solutions.npz',allow_pickle=False) as arc:
        vectors={k:arc[k] for k in arc.files}
    for k,v in vectors.items():
        assert k==hashlib.sha256(v.tobytes()).hexdigest() and np.isfinite(v).all()
    records=collections.defaultdict(list)
    with gzip.open(folder/'calls.jsonl.gz','rt') as stream:
        for line in stream:
            row=json.loads(line)
            n,s,m=(row[k] for k in ('problem','solver','mode'))
            assert n in pool and s in info['solvers'] and m in info['modes'] and row['ns']>0
            def vector_set(d,h):
                assert set(h).issubset(('x','y','z'))
                for key,rhs in [('x','q'),('y','b'),('z','h')]:
                    if key in h:
                        assert vectors[h[key]].shape==d[rhs].shape
                return [vectors[h[k]] if k in h else None for k in ('x','y','z')]
            def score(d,h):
                return assessment(d,*vector_set(d,h))
            vector_set(pool[n],row['vectors'])
            if 'ref' in pool[n] and row['found']:
                assert 'x' in row['vectors']
                row.update(score(pool[n],row['vectors']))
            elif 'infeasible' in pool[n] and 'x' in row['vectors']:
                x=vectors[row['vectors']['x']]
                assert max(norm(pool[n]['A']@x-pool[n]['b']),norm((pool[n]['G']@x-pool[n]['h']).clip(0)))>1e-7
            if n=='impossible_request':
                assert row['total_ns']>=row['ns']
                row['backup_ok']=row['backup_found'] and score(pool['reduced_support'],row['backup'])['eligible']
            records[n,s,m].append(row)
    assert len(records)==len(pool)*len(info['solvers'])*len(info['modes'])
    rows=[]
    def timing(v):
        q=np.sort(np.array(v)*1e-6)
        return dict(median=float(np.median(q)),p99=float(q[math.ceil(.99*len(q))-1]),max=float(q[-1]))
    for (n,s,m),calls in sorted(records.items()):
        assert [r['index'] for r in calls]==list(range(-3,100))
        warm,vals=calls[:3],calls[3:]
        budget=30 if n=='sparse40' else 1
        row=dict(case=n,solver=s,mode=m,n=len(vals),budget_ms=budget,
                 warmup_found=sum(r['found'] for r in warm),found=sum(r['found'] for r in vals),
                 vector_returned=sum(r['vector_returned'] for r in vals),
                 finite_returned=sum('x' in r['vectors'] for r in vals),
                 exceptions=dict(collections.Counter(r['exception'] for r in vals if r['exception'])),
                 time_ms=timing([r['ns'] for r in vals]),late=sum(r['ns']>budget*1e6 for r in vals))
        if 'ref' in pool[n]:
            good=[r for r in vals if r.get('eligible')]
            row.update(quality=len(good),on_time_quality=sum(r['ns']<=budget*1e6 for r in good))
            for metric in ['primal','distance','shifted','dx','force','action']:
                errors=[r[metric] for r in vals if metric in r]
                if errors:
                    row[metric+'_max']=max(errors)
            for key,lim in [('primal',1e-9),('distance',1e-6),('shifted',1e-6),('action',1e-2)]:
                row[key+'_pass']=sum(r.get(key,math.inf)<=lim for r in vals)
            kkt=[max(r['kkt'].values()) for r in vals if 'kkt' in r]
            row.update(complete_duals=len(kkt),kkt_max=max(kkt,default=None),
                       stationarity_max=max((r['kkt']['stationarity'] for r in vals if 'kkt' in r),default=None),
                       kkt_pass=sum(v<=1e-6 for v in kkt))
        if n=='impossible_request':
            row.update(backup=sum(r['backup_ok'] for r in vals),
                       with_backup_ms=timing([r['total_ns'] for r in vals]),
                       backup_on_time=sum(r['total_ns']<=1e6 and r['backup_ok'] for r in vals))
        rows.append(row)
    return dict(reference=tab,rows=rows,attempts=sum(r['n'] for r in rows),
                warmups=len(rows)*3,solver_versions=info['versions'],
                design_hash=receipt['design.json'])

if __name__=='__main__':
    p=argparse.ArgumentParser()
    p.add_argument('data',type=Path)
    p.add_argument('--out',type=Path,required=True)
    a=p.parse_args()
    r=verify(a.data)
    put_json(a.out,r)
    print(len(r['rows']),r['attempts'],'attempts verified')
