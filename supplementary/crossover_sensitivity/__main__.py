"""Paired dense/sparse default solver sweep with an independent force-QP reference."""
import random, time, warnings
import numpy as np
from qpsolvers import solve_problem
from scipy.sparse.linalg import spsolve_triangular
import problems, repro_measurement as rm
from run_bench import make_problem
from warmstart_controlled import numerical_reference
from repro_config import EXPECTED_SOLVERS
from supplementary.common import parse, save, dumpgz, roster, need, fingerprint

def generate(seed,n,rng,rounds):
    times={f:[] for f in ('sparse','condensed')}
    models={}
    for j in range(rounds+1):
        for form in rng.sample(list(times),2):
            start=time.perf_counter_ns()
            model=problems.srbd_mpc(n,seed=seed,form=form)
            ms=(time.perf_counter_ns()-start)*1.e-6
            if j:times[form].append(ms)
            models[form]=model
    d=models['condensed']
    s=models['sparse']
    P,G,q,h=d['P_dense'],d['G_dense'],d['q'],d['h']
    ref=numerical_reference(P,G,h,[q])['steps'][0]
    # Check affine mapping of costs independently using three test controls.
    A=s['A']
    u=np.zeros(12*n)
    offsets=[]
    for z in (u,np.ones_like(u),np.sin(np.arange(len(u)))):
        x=spsolve_triangular(A[:,:13*n],s['b']-A[:,13*n:]@z,lower=True)
        y=np.r_[x,z]
        offsets.append(float(.5*y@s['P']@y+s['q']@y-(.5*z@P@z+q@z)))
    need(np.ptp(offsets)<1e-8 and np.allclose(s['G'][:,13*n:].toarray(),G)
         and np.array_equal(s['h'],h),'Formulation mismatch')
    return models,dict(reference=ref,generator_ms=times,cost_offsets=offsets,
                        input_sha256=fingerprint(P,q,G,h,s['b']))

def case(n,seed,rng,a):
    models,data=generate(seed,n,rng,1 if a.smoke else 5)
    d=models['condensed']
    ref=data['reference']
    tasks=[(form,name) for form in models for name in EXPECTED_SOLVERS]
    rng.shuffle(tasks)
    records=[]
    for form,name in tasks:
        prob=make_problem(models[form],form=='condensed')
        raw,_=rm.measure(prob,solve_problem,1 if a.smoke else 7,1 if a.smoke else 2,
                         record_primal=True,solver=name)
        vectors={}
        for r in raw['warmup']+raw['attempts']:
            if 'x' not in r:continue
            x=np.array(r.pop('x'))
            digest=fingerprint(x)
            r['vector']=digest
            if digest not in vectors:vectors[digest]=x.tolist()
            u=x[-12*n:]
            obj=.5*u@d['P_dense']@u+d['q']@u
            r.update(cost_distance=float(abs(obj-ref['objective'])/max(1,abs(ref['objective']))),
                     first_force_err_N=float(np.max(np.abs(u[:12]-ref['first_control_N']))))
        records.append(dict(form=form,solver=name,status=raw['status'],integrity=raw['input_integrity']['unchanged'],
                            attempts=raw['attempts'],warmup=raw['warmup'],vectors=vectors))
    data.update(seed=seed,horizon=n,run=a.run,records=records)
    dumpgz(a.out/f'n{n}_s{seed}.json.gz',data)

def main():
    a=parse()
    rng=random.Random(37102+a.run)
    plan=[(n,seed) for n in (range(8,25) if not a.smoke else [10]) for seed in range(5 if not a.smoke else 1)]
    rng.shuffle(plan)
    warnings.filterwarnings('once')
    for i,(n,seed) in enumerate(plan):
        print('crossover',i+1,len(plan),n,seed,flush=True)
        case(n,seed,rng,a)
    save(a.out/'manifest.json',dict(run=a.run,smoke=a.smoke,plan=plan,versions=roster()))

if __name__=='__main__': main()
