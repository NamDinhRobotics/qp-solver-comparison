"""Fresh Linux replay and stress tests with an independently constructed KKT witness."""
import os
import argparse
import gzip
import hashlib
import json
import platform
import time
import warnings
from pathlib import Path
import numpy as np
import scipy.sparse as sp
import problems
from repro_config import EXPECTED_SOLVERS
from supplementary.robot_model_validation.model import go2, load

KEYS=('P','q','G','h','A','b')
def dense(d):
    return {k: (d[k].toarray() if sp.issparse(d[k]) else np.asarray(d[k])) for k in KEYS}

def norm(x):
    return float(np.max(np.abs(x),initial=0))

def primal(d,x):
    P,q,G,h,A,b=(d[k] for k in KEYS)
    return max(norm(A@x-b)/max(1.,norm(b)),norm((G@x-h).clip(0))/max(1.,norm(h)))

def residuals(d,x,y,z):
    P,q,G,h,A,b=(d[k] for k in KEYS)
    v=G@x-h
    return {'eq':norm(A@x-b),'ineq':norm(v.clip(0)),'stationarity':norm(P@x+q+A.T@y+G.T@z),
            'complementarity':norm(z*v),'dual_sign':norm((-z).clip(0))}

def kkt_reference(d,start=None):
    """Direct active-row reconstruction. No timing or tested backend is used here."""
    P,q,G,h,A,b=(d[k] for k in KEYS)
    n=len(q)
    np.linalg.cholesky(P)
    active=[] if start is None else list(start['active'])
    prev=None if start is None else np.asarray(start['x'])
    if prev is not None and primal(d,prev)>1e-9:
        raise ArithmeticError('infeasible initial point')
    # Stress cases start at the optimum for the stationary task. Keep feasibility
    # along the step to the next equality-constrained minimizer.
    seen=set()
    for step in range(120):
        desc=tuple(sorted(active))
        if desc in seen:
            raise ArithmeticError('active set cycle')
        seen.add(desc)
        C=np.vstack((A,G[active]))
        K=np.block([[P,C.T],[C,np.zeros((len(C),len(C)))]])
        sol=np.linalg.solve(K,np.r_[-q,b,h[active]])
        x=sol[:n]
        y=sol[n:n+len(b)]
        z=np.zeros(len(h))
        z[active]=sol[n+len(b):]
        v=G@x-h
        if prev is not None and np.max(v)>1e-9:
            hit=np.flatnonzero(v>1e-9)
            delta=G[hit]@(x-prev)
            if np.any(delta<=0):
                raise ArithmeticError('invalid blocking step')
            ratios=(h[hit]-G[hit]@prev)/delta
            j=int(np.argmin(ratios))
            prev=prev+max(0.,ratios[j])*(x-prev)
            active.append(int(hit[j]))
            continue
        if prev is not None:
            prev=x
        if np.min(z)<-1e-9:
            active.remove(int(np.argmin(z)))
        elif np.max(v)>1e-9:
            active.append(int(np.argmax(v)))
        else:
            error=residuals(d,x,y,z)
            if not all(np.isfinite(k) and k<=1e-8 for k in error.values()):
                raise ValueError(error)
            if not np.array_equal(P,np.diag(P.diagonal())):
                raise ValueError('expected diagonal positive Hessian')
            return dict(x=x.tolist(),y=y.tolist(),z=z.tolist(),residuals=error,
                        active=sorted(active),min_multiplier=float(min(z[active])) if active else None,
                        f=float(0.5*x@(P@x)+q@x),constant=float(.5*np.sum(q*q/P.diagonal())))
    raise ArithmeticError('reference failed')

def cases(group):
    if group=='accuracy':
        return {'sparse40':dense(problems.srbd_mpc(40,form='sparse',seed=0)),
                'synthetic':dense(problems.wbc_id(seed=0))}
    model=load()
    out={}
    for pose in ['nominal','tall']:
        for stance in ['0123','012']:
            source=go2(model,pose,stance)
            for scale in [0.,1.]:
                d=dense(source)
                d['P']=d['P'].copy()
                d['q']=d['q'].copy()
                # Same base weight in the two tasks, change only desired acceleration.
                d['P'][:6,:6]=np.eye(6)*100.
                target=np.array([10.,-5.,6.,0.,0.,0.])*scale
                d['q'][:6]=-100.*target
                d['meta']=dict(source['meta'],tangent_target=target.tolist(),base_weight=100.)
                out[pose+'_'+stance+('_push' if scale else '_rest')]=d
    # Keep all hard physical rows. A capacity reduction caps total vertical support.
    # With a hard non-downward COM request, the third base equation proves infeasibility.
    d=out['nominal_0123_push']
    cap=np.zeros(len(d['q']))
    cap[20::3]=1.
    accel=np.zeros_like(cap)
    accel[:18]=-d['A'][2,:18]
    assert np.allclose(d['A'][2,18:],-cap[18:],rtol=0,atol=1e-12)
    assert -d['b'][2]>90.
    reduced=dict(d,G=np.vstack([d['G'],cap]),h=np.r_[d['h'],90.])
    out['reduced_support']=reduced
    out['impossible_request']=dict(reduced,G=np.vstack([reduced['G'],accel]),h=np.r_[reduced['h'],0.])
    # Positive control with a direct pair of incompatible lower/upper bounds.
    out['contradiction']=dense(problems.wbc_id(seed=0,infeasible=True))
    return out

def json_ready(d):
    return {k:v.tolist() if isinstance(v,np.ndarray) else v for k,v in d.items()}

def prepare(group):
    data=cases(group)
    for name,d in data.items():
        if name in ('impossible_request','contradiction'):
            # Verify a Farkas ray, in exactly the coordinates passed to solvers.
            y=np.zeros(len(d['b']))
            z=np.zeros(len(d['h']))
            if name=='impossible_request':
                y[2]=1.
                z[-2:]=1.
            else:
                z[4]=z[-1]=1.
            gap=float(d['b']@y+d['h']@z)
            err=norm(d['A'].T@y+d['G'].T@z)
            assert err<1e-12 and gap<0 and z.min()>=0
            d['infeasible']=dict(y=y.tolist(),z=z.tolist(),gap=gap,error=err)
        else:
            start=data[name.replace('_push','_rest')]['ref'] if '_push' in name else None
            d['ref']=kkt_reference(d,start)
            if '_push' in name:
                f=6*len(d['meta']['feet'])
                ids=d['ref']['active']
                assert any(j<f and j%6<4 for j in ids) and any(j>=f for j in ids)
                assert d['ref']['min_multiplier']>1e-8
    return data

def assessment(d,x,y=None,z=None):
    P,q,G,h,A,b=(d[k] for k in KEYS)
    ref=d['ref']
    x0=np.asarray(ref['x'])
    f=.5*x@(P@x)+q@x
    dist=abs(float(f)-ref['f'])
    primal_err=primal(d,x)
    offset=520 if len(x)==1000 else 18
    val=dict(primal=primal_err,dx=norm(x-x0),force=norm((x-x0)[offset:]),
             action=norm((x-x0)[offset:offset+12]),distance=dist/max(1.,abs(ref['f'])),
             shifted=dist/max(1.,abs(ref['f']+ref['constant'])))
    val['eligible']=primal_err<=1e-7 and val['distance']<=1e-6
    if y is not None and z is not None:
        val['kkt']=residuals(d,x,y,z)
    return val

def put_json(path,obj):
    with path.open('x') as f:
        json.dump(obj,f,allow_nan=False,indent=2,sort_keys=True)
        f.write('\n')

def safe_vector(v,n):
    if v is None:
        return None
    t=np.asarray(v,float).reshape(-1)
    return t if t.shape==(n,) and np.isfinite(t).all() else None

def record(group,repeats,out):
    from matched_tolerance import TOL, solver_versions
    from qpsolvers import Problem,solve_problem,available_solvers
    if sorted(EXPECTED_SOLVERS)!=sorted(available_solvers):
        raise RuntimeError(f'unexpected solver roster {available_solvers}')
    out.mkdir()
    pool=prepare(group)
    solvers=sorted(EXPECTED_SOLVERS)
    modes=['default','tight'] if group=='accuracy' else ['default']
    tosave={}
    template={}
    for name,d in pool.items():
        sparse=name=='sparse40'
        mm={k:d[k] for k in KEYS}
        if sparse:
            for k in ('P','G','A'):
                mm[k]=sp.csc_matrix(mm[k])
        template[name]=mm
        for k in KEYS:
            tosave[name+'_'+k]=mm[k].toarray() if sp.issparse(mm[k]) else mm[k]
    with (out/'instances.npz').open('xb') as f:
        np.savez_compressed(f,**tosave)
    paced=os.getenv('RICO_PACED')=='1'
    info={'paced':paced,'experiment':group,'repeats':repeats,'warmup':3,'settings':TOL,
          'seed':271828,'modes':modes,'solvers':solvers,'versions':solver_versions(),
          'python':platform.python_version(),
          'instances':{name:{k:v for k,v in d.items() if k not in KEYS} for name,d in pool.items()}}
    put_json(out/'design.json',info)
    rng=np.random.default_rng(info['seed'])
    jobs=[(n,s,m) for n in sorted(pool) for s in solvers for m in modes]
    vecs={}
    def copy(n):
        return Problem(*(template[n][k].copy() for k in KEYS))
    def capture(sol,d):
        vectors={}
        if sol is None:
            return vectors
        for key,rhs in [('x','q'),('y','b'),('z','h')]:
            v=safe_vector(getattr(sol,key,None),len(d[rhs]))
            if v is not None:
                k=hashlib.sha256(v.tobytes()).hexdigest()
                vecs.setdefault(k,v.copy())
                vectors[key]=k
        return vectors
    # Inputs are copied outside the timed wrapper. The optional backup path
    # includes the primal feasibility test, construction of its Problem and solve.
    def call(n,s,m,j):
        prob=copy(n)
        d=pool[n]
        kw={} if m=='default' else TOL.get(s,{})
        sol=None
        failure=None
        t0=time.perf_counter_ns()
        try:
            sol=solve_problem(prob,solver=s,**kw)
        except Exception as e:
            failure=type(e).__name__
        t1=time.perf_counter_ns()
        ok=bool(sol is not None and sol.found)
        backup=None
        if n=='impossible_request':
            x=safe_vector(getattr(sol,'x',None),len(d['q']))
            if not ok or x is None or primal(d,x)>1e-7:
                backup=solve_problem(copy('reduced_support'),solver='daqp')
        t2=time.perf_counter_ns()
        row=dict(problem=n,solver=s,mode=m,index=j,ns=t1-t0,found=ok,
                 exception=failure,vector_returned=bool(getattr(sol,'x',None) is not None),
                 vectors=capture(sol,d))
        if n=='impossible_request':
            if backup is None:
                raise ValueError('accepted impossible request')
            row.update(total_ns=t2-t0,backup_found=bool(backup.found),
                       backup=capture(backup,pool['reduced_support']))
        if paced:
            time.sleep(max(.001,(t2-t0)*1e-9))
        return row
    with (out/'calls.jsonl.gz').open('xb') as target, gzip.GzipFile(fileobj=target,mode='wb') as raw:
        with warnings.catch_warnings():
            warnings.simplefilter('ignore')
            for j in range(-3,repeats):
                rng.shuffle(jobs)
                for n,s,m in jobs:
                    record=call(n,s,m,j)
                    raw.write((json.dumps(record,allow_nan=False)+'\n').encode())
                if j%10==0:
                    print(group,'round',j,len(vecs),'distinct vectors',flush=True)
    with (out/'solutions.npz').open('xb') as f:
        np.savez_compressed(f,**vecs)
    put_json(out/'receipt.json',{p.name:hashlib.sha256(p.read_bytes()).hexdigest() for p in out.iterdir()})

def main():
    p=argparse.ArgumentParser()
    p.add_argument('group',choices=['stress','accuracy'])
    p.add_argument('--repeats',type=int,default=100)
    p.add_argument('--out',type=Path,required=True)
    a=p.parse_args()
    if a.repeats<1:
        p.error('repeats must be positive')
    record(a.group,a.repeats,a.out)

if __name__=='__main__':
    main()
