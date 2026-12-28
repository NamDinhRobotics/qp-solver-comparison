"""Preassembled Go2 stress stream with a status and residual gate in the timer."""
import argparse
import collections
import gzip
import hashlib
import json
import math
from pathlib import Path
import time
import warnings
import numpy as np
from .audit_qps import KEYS,assessment,primal,safe_vector,put_json,residuals

SOLVERS=('daqp','quadprog','piqp','osqp')
NAMES=tuple(f'{pose}_{feet}_{task}' for pose in ('nominal','tall')
            for feet in ('0123','012') for task in ('rest','push'))
FAULT='impossible_request'
BACKUP='reduced_support'
SEED=842733

def digest(p):
    return hashlib.sha256(p.read_bytes()).hexdigest()

def schedule():
    rng=np.random.default_rng(SEED)
    for block in range(-1,100):
        cases=list(NAMES)*12+[FAULT]*4
        rng.shuffle(cases)
        for j,name in enumerate(cases):
            order=list(SOLVERS)
            rng.shuffle(order)
            for solver in order:
                yield block*100+j,name,solver

def pool(folder):
    rec=json.loads((folder/'receipt.json').read_text())
    assert all(rec[k]==digest(folder/k) for k in ('instances.npz','design.json'))
    d=json.loads((folder/'design.json').read_text())
    assert d['experiment']=='stress'
    cases={n:d['instances'][n] for n in (*NAMES,FAULT,BACKUP)}
    with np.load(folder/'instances.npz',allow_pickle=False) as z:
        for n,e in cases.items():
            e.update({k:z[n+'_'+k] for k in KEYS})
            if n!=FAULT:
                ref=e['ref']
                assert max(residuals(e,*(np.array(ref[k]) for k in ('x','y','z'))).values())<=1e-8
            else:
                y,zeta=(np.array(e['infeasible'][k]) for k in ('y','z'))
                assert min(zeta)>=0 and np.max(abs(e['A'].T@y+e['G'].T@zeta))<1e-12
                assert e['b']@y+e['h']@zeta<0
    return cases,rec

def record(stress,out):
    from qpsolvers import Problem,solve_problem
    from matched_tolerance import solver_versions
    out.mkdir()
    data,rec=pool(stress)
    put_json(out/'design.json',dict(stress=rec,solvers=list(SOLVERS),fallback='daqp',
                                   seed=SEED,warmup=100,count=10000,versions=solver_versions(),
                                   target_ns=1000000,threshold=1e-7,minimum_rest_ns=1000000))
    vectors={}
    def key(x):
        if x is None:
            return None
        code=hashlib.sha256(x.tobytes()).hexdigest()
        vectors.setdefault(code,x.copy())
        return code
    def path(n,s):
        d=data[n]
        try:
            a=solve_problem(Problem(*(d[k].copy() for k in KEYS)),solver=s)
            x=safe_vector(a.x,len(d['q']))
            usable=bool(a.found and x is not None and primal(d,x)<=1e-7)
            return bool(a.found),x,usable,None
        except Exception as e:
            return False,None,False,type(e).__name__
    previous=None
    with gzip.open(out/'stream.jsonl.gz','xt') as f,warnings.catch_warnings():
        warnings.simplefilter('ignore')
        for i,n,s in schedule():
            start=time.perf_counter_ns()
            ok,x,accept,ex=path(n,s)
            primary=time.perf_counter_ns()
            other=None
            if not accept:
                # The task object indicates whether it has a removable acceleration
                # request. Do not consult the optimum or the feasibility certificate.
                other=BACKUP if n==FAULT else n
                by,u,check,err=path(other,'daqp')
            end=time.perf_counter_ns()
            row=dict(i=i,case=n,solver=s,found=ok,x=key(x),accepted=accept,error=ex,
                     primary_ns=primary-start,total_ns=end-start,
                     release_ns=start-previous if previous is not None else None)
            if other is not None:
                row.update(backup=other,backup_found=by,u=key(u),backup_valid=check,backup_error=err)
            f.write(json.dumps(row,allow_nan=False)+'\n')
            if i%1000==0 and s=='daqp':
                print('step',i,n,flush=True)
            previous=start
            time.sleep(max(.001,(end-start)*1e-9))
    with (out/'vectors.npz').open('xb') as f:
        np.savez_compressed(f,**vectors)
    put_json(out/'receipt.json',{p.name:digest(p) for p in out.iterdir()})

def verify(stress,folder):
    receipt=json.loads((folder/'receipt.json').read_text())
    assert set(receipt)=={'design.json','stream.jsonl.gz','vectors.npz'}
    assert all(digest(folder/k)==v for k,v in receipt.items())
    data,rec=pool(stress)
    design=json.loads((folder/'design.json').read_text())
    assert design['stress']==rec and design['seed']==SEED
    with np.load(folder/'vectors.npz',allow_pickle=False) as z:
        vec={k:z[k] for k in z}
    assert all(k==hashlib.sha256(v.tobytes()).hexdigest() and np.isfinite(v).all() for k,v in vec.items())
    use=collections.defaultdict(list)
    def validate(n,ok,k):
        x=vec[k] if k is not None else None
        valid=bool(ok and x is not None and primal(data[n],x)<=1e-7)
        assert n!=FAULT or not valid
        if not valid:
            return False,False
        return True,assessment(data[n],x)['eligible']
    elapsed=None
    with gzip.open(folder/'stream.jsonl.gz','rt') as f:
        for (i,n,s),line in zip(schedule(),f,strict=True):
            row=json.loads(line)
            assert (i,n,s)==(row['i'],row['case'],row['solver'])
            assert row['total_ns']>=row['primary_ns']>0
            if elapsed is not None:
                assert row['release_ns']>=elapsed+max(1000000,elapsed)
            else:
                assert row['release_ns'] is None
            elapsed=row['total_ns']
            valid,quality=validate(n,row['found'],row['x'])
            assert valid==row['accepted'] and ('backup' in row)==(not valid)
            row['primary_quality']=quality
            if not valid:
                assert row['backup']==(BACKUP if n==FAULT else n)
                bvalid,quality=validate(row['backup'],row['backup_found'],row['u'])
                assert bvalid==row['backup_valid']
            row['delivered']=quality
            if i>=0:
                use[s].append(row)
    def tab(a):
        ns=sorted(r['total_ns'] for r in a)
        return dict(n=len(a),median_us=float(np.median(ns)*.001),p99_us=ns[math.ceil(.99*len(a))-1]/1000,
                    max_us=ns[-1]/1000,late=sum(t>1000000 for t in ns),
                    found=sum(r['found'] for r in a),primary_gate=sum(r['accepted'] for r in a),
                    primary_quality=sum(r['primary_quality'] for r in a),backup=sum('backup' in r for r in a),
                    backup_gate=sum(bool(r.get('backup_valid')) for r in a),
                    exceptions=sum(bool(r['error'] or r.get('backup_error')) for r in a),
                    accepted_but_outside_screen=sum(r['accepted'] and not r['primary_quality'] for r in a),
                    delivered=sum(r['delivered'] for r in a),
                    delivered_in_budget=sum(r['delivered'] and r['total_ns']<=1000000 for r in a))
    def analyze(rows):
        assert len(rows)==10000 and [r['i'] for r in rows]==list(range(10000))
        changes=[b for a,b in zip(rows,rows[1:]) if a['case'].split('_')[1]!=b['case'].split('_')[1]
                 and FAULT not in (a['case'],b['case'])]
        return dict(all=tab(rows),tight=tab([r for r in rows if r['case'].endswith('_push')]),
                    rest=tab([r for r in rows if r['case'].endswith('_rest')]),
                    fault=tab([r for r in rows if r['case']==FAULT]),changed_support=tab(changes),
                    blocks=[tab(rows[j:j+100]) for j in range(0,len(rows),100)])
    return dict(rows={s:analyze(use[s]) for s in SOLVERS},design=design,
                measured=sum(map(len,use.values())),warmup=len(SOLVERS)*100)

def main():
    p=argparse.ArgumentParser()
    p.add_argument('--stress-data',type=Path,required=True)
    p.add_argument('--out',type=Path,required=True)
    p.add_argument('--verify',type=Path)
    a=p.parse_args()
    if a.verify:
        d=verify(a.stress_data,a.verify)
        put_json(a.out,d)
        for name,q in d['rows'].items():
            print(name,q['all'])
    else:
        record(a.stress_data,a.out)

if __name__=='__main__':
    main()
