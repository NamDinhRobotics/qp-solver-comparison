"""Interleave original and inscribed force constraints on the same four loaded Go2 tasks."""
import argparse
import collections
import gzip
import hashlib
import json
import math
import os
from pathlib import Path
import platform
import random
import statistics as st
import time
import warnings

import numpy as np

from .audit_qps import KEYS, assessment, norm, put_json, residuals, safe_vector
from .contact import inner_polygon, verified_reference
from .provenance import need, read, sha
from repro_config import EXPECTED_SOLVERS

SEED=801513
SIDES=16
MODES=('outer','inner')
CASES=tuple(f'{posture}_{stance}_push' for posture in ('nominal','tall') for stance in ('0123','012'))
SOLVERS=tuple(sorted(EXPECTED_SOLVERS))
MU=.6
CONE_TOL=1e-6   # Newton
REPS=100
WARM=3

def cone_excess(x):
    f=np.asarray(x)[18:].reshape(-1,3)
    return float(max(0.,np.max(np.hypot(f[:,0],f[:,1])-MU*f[:,2])))

def inputs(stress):
    receipt=read(stress/'receipt.json')
    for p in ('design.json','instances.npz'):
        need(sha(stress/p)==receipt[p],'stress input changed')
    initial=read(stress/'design.json')['instances']
    result={}
    with np.load(stress/'instances.npz',allow_pickle=False) as matrices:
        for k in CASES:
            d={f:matrices[k+'_'+f] for f in KEYS}
            other=inner_polygon(d,sides=SIDES)
            for key in ('A','b','P','q'):
                need(np.array_equal(d[key],other[key]),'non-contact data changed')
            need(np.array_equal(d['G'][-24:],other['G'][-24:]) and
                 np.array_equal(d['h'][-24:],other['h'][-24:]),'torque limits changed')
            rest=initial[k.replace('_push','_rest')]['ref']['x']
            d['ref']=initial[k]['ref']
            other['ref']=verified_reference(other,rest_x=np.array(rest))
            for kind,task in [('outer',d),('inner',other)]:
                r=task['ref']
                residual=residuals(task,*(np.array(r[t]) for t in ('x','y','z')))
                need(max(residual.values())<=1e-8,'reference KKT')
                need(abs(r['f']-float(.5*np.array(r['x'])@task['P']@r['x']+
                                      task['q']@r['x']))<1e-8,'reference cost')
                if kind=='inner':
                    need(cone_excess(r['x'])<1.e-8,'interior polygon violated')
                result[k,kind]=task
            need(other['ref']['f']+1.e-8>=d['ref']['f'],'inner minimum decreased')
    return result

def schedule():
    rng=random.Random(SEED)
    keys=[(n,k,s) for n in CASES for k in MODES for s in SOLVERS]
    for i in range(-WARM,REPS):
        rng.shuffle(keys)
        for n,k,s in keys:
            yield i,n,k,s

def design(stress,problems):
    return dict(schema=1,seed=SEED,forms=MODES,cases=CASES,solvers=SOLVERS,
                mu=MU,sides=SIDES,cone_tolerance_N=CONE_TOL,
                repeats=REPS,warmups=WARM,inputs=sha(stress/'instances.npz'),
                source=sha(Path(__file__)),contact=sha(Path(__file__).with_name('contact.py')),
                arrays={n+'_'+k+'_'+f:hashlib.sha256(np.asarray(v[f],dtype='<f8').tobytes()).hexdigest()
                        for (n,k),v in problems.items() for f in KEYS})

def collect(stress,out):
    from matched_tolerance import solver_versions
    from qpsolvers import Problem, solve_problem, available_solvers
    from threadpoolctl import threadpool_info
    need(platform.system()=='Linux' and len(os.sched_getaffinity(0))==1,'use single-core Linux')
    need(os.environ.get('RICO_PACED')=='1' and (out.parent/'begin.json').exists(),'use paced guard')
    need(tuple(sorted(available_solvers))==SOLVERS and len(SOLVERS)==11,'wrong roster')
    p=inputs(stress)
    blas=[x['num_threads'] for x in threadpool_info() if x['user_api']=='blas']
    need(blas and max(blas)==1,'single-thread BLAS required')
    out.mkdir()
    record=design(stress,p)
    record.update(versions=solver_versions(),cpu=sorted(os.sched_getaffinity(0)),blas=blas,
                  references={n+'_'+k:d['ref'] for (n,k),d in p.items()})
    put_json(out/'design.json',record)
    with (out/'instances.npz').open('xb') as f:
        np.savez_compressed(f,**{n+'_'+k+'_'+key:d[key] for (n,k),d in p.items() for key in KEYS})
    vectors={}
    with (out/'calls.jsonl.gz').open('xb') as f, gzip.GzipFile(fileobj=f,mode='wb') as outlog:
        with warnings.catch_warnings():
            warnings.simplefilter('ignore')
            for i,n,k,s in schedule():
                d=p[n,k]
                problem=Problem(*(d[a].copy() for a in KEYS))
                answer=error=None
                start=time.perf_counter_ns()
                try:
                    answer=solve_problem(problem,solver=s)
                except Exception as e:
                    error=type(e).__name__
                dt=time.perf_counter_ns()-start
                fields={}
                for name,key in [('x','q'),('y','b'),('z','h')]:
                    value=safe_vector(getattr(answer,name,None),len(d[key]))
                    if value is not None:
                        h=hashlib.sha256(value.tobytes()).hexdigest()
                        fields[name]=h
                        if h not in vectors:
                            vectors[h]=value.copy()
                row=dict(index=i,case=n,form=k,solver=s,ns=dt,exception=error,
                         found=bool(getattr(answer,'found',False)),vectors=fields)
                outlog.write((json.dumps(row,allow_nan=False)+'\n').encode())
                time.sleep(max(.001,dt/1.e9))
    with (out/'vectors.npz').open('xb') as f:
        np.savez_compressed(f,**vectors)
    need(design(stress,p)['arrays']==record['arrays'],'input was modified')
    put_json(out/'receipt.json',{q.name:sha(q) for q in out.iterdir()})

def summarize(rows):
    times=sorted(a['ns'] for a in rows)
    return dict(n=len(rows),median_us=st.median(times)/1.e3,p99_us=times[math.ceil(.99*len(times))-1]/1.e3,
              maximum_us=times[-1]/1.e3,success=sum(x['found'] for x in rows),
              quality=sum(x['quality'] for x in rows),
              quality_in_time=sum(x['quality'] and x['ns']<=1000000 for x in rows),
              meets_cone=sum(x['cone'] for x in rows),
              quality_and_cone=sum(x['quality'] and x['cone'] for x in rows),
              all_in_time=sum(x['quality'] and x['cone'] and x['ns']<=1000000 for x in rows),
              late=sum(x['ns']>1000000 for x in rows),
              exceptions=dict(collections.Counter(x['exception'] for x in rows if x['exception'])),
              max_cone_excess_N=max((x['excess'] for x in rows if x['excess'] is not None),default=None))

def verify(stress,folder):
    proof=read(folder/'receipt.json')
    need(set(proof)=={'vectors.npz','calls.jsonl.gz','design.json','instances.npz'},'missing input files')
    need(all(sha(folder/k)==v for k,v in proof.items()),'checksum')
    p=inputs(stress)
    meta=read(folder/'design.json')
    expected=design(stress,p)
    # Polygon trigonometry can differ in the last bit on a different libm.
    for key,val in expected.items():
        if key!='arrays':
            need(meta[key]==json.loads(json.dumps(val)),'design drift: '+key)
    for (name,mode),problem in p.items():
        r=meta['references'][name+'_'+mode]
        x,y,z=(np.array(r[k]) for k in ('x','y','z'))
        need(max(residuals(problem,x,y,z).values())<1e-8 and
             abs(problem['ref']['f']-r['f'])<=1e-7 and norm(x-problem['ref']['x'])<1e-6,'reference')
    # Every timed input array is saved to avoid relying on cross-platform reconstruction.
    with np.load(folder/'instances.npz',allow_pickle=False) as matrices:
        need(set(matrices.files)==set(meta['arrays']),'matrix count')
        for (name,mode),problem in p.items():
            for field in KEYS:
                key=name+'_'+mode+'_'+field
                original=matrices[key]
                need(hashlib.sha256(original.astype('<f8').tobytes()).hexdigest()==meta['arrays'][key],
                     'matrix hash')
                need(np.allclose(original,problem[field],rtol=0,atol=1e-14),'matrix changed')
                problem[field]=original
            problem['ref']=meta['references'][name+'_'+mode]
    with np.load(folder/'vectors.npz',allow_pickle=False) as f:
        vectors={k:f[k] for k in f.files}
    need(all(np.isfinite(v).all() and hashlib.sha256(v.tobytes()).hexdigest()==k for k,v in
             vectors.items()),'vector archive changed')
    samples=collections.defaultdict(list)
    warmup=collections.defaultdict(list)
    with gzip.open(folder/'calls.jsonl.gz','rt') as f:
        for tag,line in zip(schedule(),f,strict=True):
            r=json.loads(line)
            i,n,k,s=tag
            need(tag==(r['index'],r['case'],r['form'],r['solver']) and r['ns']>0,'order')
            d=p[n,k]
            v={key:vectors[digest] for key,digest in r['vectors'].items()}
            usable=bool(r['found'] and 'x' in v)
            if usable:
                test=assessment(d,**v)
                r['quality']=test['eligible']
                r['excess']=cone_excess(v['x'])
                r['cone']=r['excess']<=CONE_TOL
            else:
                r.update(quality=False,excess=None,cone=False)
            (samples if i>=0 else warmup)[n,k,s].append(r)
    need(len(samples)==len(warmup)==88,'missing cells')
    need(all(len(v)==REPS for v in samples.values()) and
         all(len(v)==WARM for v in warmup.values()),'missing attempts')
    output=dict(attempts=REPS*len(samples),warmups=WARM*len(warmup),sides=SIDES,
                cone_tolerance_N=CONE_TOL,by_mode={},by_solver={},by_case={},cells=[])
    for k in MODES:
        output['by_mode'][k]=summarize([r for (n,m,s),v in samples.items() if m==k for r in v])
        output['by_solver'][k]={s:summarize([r for n in CASES for r in samples[n,k,s]]) for s in SOLVERS}
        output['by_case'][k]={n:summarize([r for s in SOLVERS for r in samples[n,k,s]]) for n in CASES}
    for (n,k,s),v in sorted(samples.items()):
        output['cells'].append(dict(case=n,form=k,solver=s,warm_success=sum(x['found']
               for x in warmup[n,k,s]),**summarize(v)))
    return output

if __name__=='__main__':
    ap=argparse.ArgumentParser(description=__doc__)
    ap.add_argument('--stress-data',type=Path,required=True)
    ap.add_argument('--verify',type=Path)
    ap.add_argument('--out',type=Path,required=True)
    a=ap.parse_args()
    need(__debug__,'use assertions')
    if a.verify:
        d=verify(a.stress_data,a.verify)
        put_json(a.out,d)
        print(d['by_mode'])
    else:
        collect(a.stress_data,a.out)
