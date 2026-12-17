"""OSQP interval and tolerance factorial on identical closed-loop inputs. No tuning per seed."""
from itertools import product
from time import perf_counter_ns
import random, warnings
import osqp
import numpy as np
import scipy.sparse as sp
import warmstart_controlled as wc
import matched_tolerance as mt
import problems
from supplementary.common import parse,save,dumpgz,roster,need,fingerprint

SIGMAS=[0.,2.e-5,1.e-4,5.e-4,2.e-3]
INTERVALS=[1,5,10,25]
EPS=[1e-3,1e-5,1e-7,1e-9]

def score(P,G,h,q,x,y,ref):
    gx=G@x
    viol=float(max(0.,np.max(gx-h)))
    px=P@x
    f=float(.5*x@px+q@x)
    obj=abs(f-ref['objective'])/max(1.,abs(ref['objective']))
    primal=viol/max(1.,float(np.max(abs(h))))
    dual=G.T@y
    stationarity=float(np.max(abs(px+q+dual)))/max(1.,np.max(abs(px)),np.max(abs(q)),np.max(abs(dual)))
    return dict(objective=f,cost_error=obj,violation_N=viol,primal=primal,
                stationarity_rel=float(stationarity),stationarity_inf=float(np.max(abs(px+q+dual))),
                negative_multiplier=float(max(0.,-np.min(y))),
                complementarity_inf=float(np.max(abs(y*(gx-h)))),
                first_force_err_N=float(np.max(abs(x[:12]-ref['first_control_N']))),
                passed=bool(obj<=1e-6 and primal<=1e-7))

def leg(seq,ct,eps,warm):
    P,G,h,qs,ref=seq
    solver=osqp.OSQP()
    solver.setup(P=sp.csc_matrix(P),q=qs[0],A=sp.csc_matrix(G),l=np.full(len(h),-np.inf),u=h,
                 verbose=False,check_termination=ct,warm_starting=warm,eps_abs=eps,eps_rel=eps)
    settings={k:getattr(solver.settings,k) for k in ('eps_abs','eps_rel','check_termination','max_iter','scaling','adaptive_rho','warm_starting')}
    need(settings['check_termination']==ct and bool(settings['warm_starting'])==warm)
    need(settings['eps_abs']==settings['eps_rel']==eps)
    init=solver.solve(raise_error=False)
    rows=[]
    X=np.full((len(qs),len(qs[0])),np.nan)
    Y=np.full((len(qs),len(h)),np.nan)
    if init.info.status_val==1:
        for k,q in enumerate(qs):
            start=perf_counter_ns()
            solver.update(q=q)
            result=solver.solve(raise_error=False)
            ms=(perf_counter_ns()-start)*1e-6
            m=result.info
            success=m.status_val==1 and np.isfinite(result.x).all() and np.isfinite(result.y).all()
            r=dict(step=k,ms=ms,status=m.status,iterations=m.iter,code=m.status_val,ok=bool(success),
                   rho_updates=m.rho_updates)
            if success:
                X[k]=result.x
                Y[k]=result.y
                r.update(score(P,G,h,q,X[k],Y[k],ref['steps'][k]))
            rows.append(r)
            if not success:break
    return dict(ct=ct,eps=eps,warm=warm,settings=settings,init=init.info.status,
                attempts=rows,unattempted=len(qs)-len(rows)),X,Y

def main():
    a=parse()
    warnings.filterwarnings('once')
    rng=random.Random(11851+a.run)
    steps=4 if a.smoke else 60
    seeds=range(1 if a.smoke else 5)
    plan=list(product(seeds,range(1 if a.smoke else len(SIGMAS))))
    rng.shuffle(plan)
    for s,j in plan:
        print('OSQP',s,j,flush=True)
        P,G,h,qs,info=wc.closed_loop_sequence(steps,10,s,sigma=SIGMAS[j])
        ref=wc.numerical_reference(P,G,h,qs)
        options=list(product(INTERVALS,EPS,[False,True]))
        rng.shuffle(options)
        values=[]
        vectors={}
        for i,(ct,eps,warm) in enumerate(options):
            out,x,y=leg((P,G,h,qs,ref),ct,eps,warm)
            values.append(out)
            vectors['x'+str(i)]=x
            vectors['y'+str(i)]=y
        stem=f's{s}_j{j}'
        with (a.out/(stem+'.npz')).open('xb') as f:
            np.savez_compressed(f,P=P,G=G,h=h,qs=np.asarray(qs),**vectors)
        dumpgz(a.out/(stem+'.json.gz'),dict(run=a.run,seed=s,j=j,info=info,reference=ref,
                      sha256=fingerprint(P,G,h,qs),cases=values))
    for seed in seeds:
        # Extend Table 6 with the independent, leave-one-solver-out protocol.
        data={}
        mt.run(problems.srbd_mpc(10 if a.smoke else 40,form='sparse',seed=seed),
               False,'sparse',data,1 if a.smoke else 5,1 if a.smoke else 2)
        mt.run(problems.wbc_id(seed=seed),True,'wbc',data,1 if a.smoke else 5,1 if a.smoke else 2)
        dumpgz(a.out/f'table6_{seed}.json.gz',data)
    save(a.out/'manifest.json',dict(run=a.run,smoke=a.smoke,versions=roster(),plan=plan,
                                   objective_limit=1e-6,feasibility_limit=1e-7))

if __name__=='__main__':main()
