"""Validate all step records and only compare speed at a stated accuracy target."""
import itertools as it, sys, json, math
from collections import defaultdict,Counter
import numpy as np
from supplementary.common import readgz,verify_runs,need,fingerprint
from supplementary.statistical_analysis.paired import crossed
from repro_config import EXPECTED_SOLVERS

def rescore(data,files):
    from .__main__ import score
    from warmstart_controlled import numerical_reference,closed_loop_sequence
    P,G,h,qs=[files[k] for k in ['P','G','h','qs']]
    need(fingerprint(P,G,h,qs)==data['sha256'])
    a,b,c,d,_=closed_loop_sequence(60,10,data['seed'],sigma=data['info']['sigma'])
    need(fingerprint(a,b,c,d)==data['sha256'],'Regenerated sequence differs')
    ref=numerical_reference(P,G,h,list(qs))
    for i,r in enumerate(data['cases']):
        X,Y=files['x'+str(i)],files['y'+str(i)]
        need(X.shape==(60,120) and Y.shape==(60,240))
        for k,v in enumerate(r['attempts']):
            if v['ok']:
                need(np.isfinite(X[k]).all() and np.isfinite(Y[k]).all())
                m=score(P,G,h,qs[k],X[k],Y[k],ref['steps'][k])
                need(all(math.isclose(val,v[key],rel_tol=1e-8,abs_tol=1.e-10) for key,val in m.items()),'OSQP score')
            else: need(np.isnan(X[k]).all() and np.isnan(Y[k]).all())

def compare(legs):
    need(len(legs)==15 and set(legs)==set(it.product(range(3),range(5))))
    out={}
    for label,warm in [('reset',False),('warm',True)]:
        runs=[legs[g][warm] for g in sorted(legs)]
        rows=[x for t in runs for x in t['attempts']]
        ok=[r for r in rows if r['ok']]
        bad=sum(not r['passed'] for r in ok)
        comparable=(len(ok)==900 and bad==0)
        out[label]=dict(expected=900,attempted=len(rows),ok=len(ok),outside=bad,eligible=comparable,
            termination=Counter(x['status'] for x in rows),maxima={k:max((v[k] for v in ok),default=None)
             for k in ['first_force_err_N','cost_error','primal','violation_N','stationarity_inf',
                       'stationarity_rel','complementarity_inf','negative_multiplier']})
        if len(ok)==900:
            times=np.array([np.median([r['ms'] for r in leg['attempts']]) for leg in runs]).reshape(3,5)
            out[label]['ms']=crossed(times)
            out[label]['median_iterations']=float(np.median([r['iterations'] for r in ok]))
    out['by_seed']={}
    for seed in range(5):
        trace={}
        for label,warm in [('reset',False),('warm',True)]:
            parts=[legs[b,seed][warm]['attempts'] for b in range(3)]
            calls=[r for p in parts for r in p if r['ok']]
            trace[label]=dict(n_ok=len(calls),outside=[sum(r['ok'] and not r['passed'] for r in p) for p in parts],
                max_first_force_err_N=max((r['first_force_err_N'] for r in calls),default=None),
                median_iterations=float(np.median([r['iterations'] for r in calls])) if len(calls)==180 else None)
        if all(trace[k]['n_ok']==180 for k in ('reset','warm')):
            def typical(b,warm):
                return np.median([r['ms'] for r in legs[b,seed][warm]['attempts']])
            trace['raw_run_ratios']=[float(typical(b,False)/typical(b,True)) for b in range(3)]
        out['by_seed'][str(seed)]=trace
    out['eligible']=out['reset']['eligible'] and out['warm']['eligible']
    if all('ms' in out[k] for k in ('reset','warm')):
        ratios=np.asarray(out['reset']['ms']['cells'])/out['warm']['ms']['cells']
        out['raw_reset_over_warm']=crossed(ratios)
        out['screened_ratio']=float(np.median(ratios)) if out['eligible'] else None
    return out

def audit_table6(tables,numerical):
    from repro_measurement import independent_reference,primal_violation
    output={}
    for k in ('sparse','wbc'):
        summary={}
        for solver,mode in it.product(EXPECTED_SOLVERS,('default','matched')):
            subset=[entry[k] for entry in tables]
            records=[entry['rows'][solver][mode] for entry in subset]
            attained=0
            for e,z in zip(subset,records):
                vals=e['reference_solvers']
                ref,used,_=independent_reference(vals,excluded=solver)
                need(solver not in z['reference_solvers'] and z['reference_leave_one_out']==ref and used==z['reference_solvers'])
                need(len(z['attempts'])==5 and len(z['warmup'])==2)
                for a in z['attempts']:
                    if a['status']!='ok':continue
                    need(a['attained_primal_target']==(primal_violation(a)<=1e-9))
                    attained+=int(a['attained_primal_target'])
                    if ref is None: need(a['objective_distance'] is None)
                    else:need(abs(a['objective_distance']-abs(a['objective']-ref)/max(1.,abs(ref)))<1e-12)
            successes=[x for z in records for x in z['attempts'] if x['status']=='ok']
            summary[solver+'_'+mode]=dict(n=75,n_ok=len(successes),attained=attained,
                configurable=records[0]['matched_settings_available'],
                complete_target=all(t['attained_primal_target'] for t in records),
                n_reference=sum(z['reference_available'] for z in records),
                max_primal=max((primal_violation(x) for x in successes),default=None),
                max_objective_distance=max((x['objective_distance'] for x in successes if x['objective_distance'] is not None),default=None))
        output[k]=summary
    if numerical:
        import problems
        from repro_measurement import metrics
        for i,t in enumerate(tables):
            for name,m in dict(sparse=problems.srbd_mpc(40,seed=i%5),wbc=problems.wbc_id(seed=i%5)).items():
                for z in t[name]['rows'].values():
                    for row in z.values():
                        for a in row['attempts']:
                            if a['status']!='ok':continue
                            u=metrics(*(m[k] for k in ('P','q','G','h','A','b')),a['x'])
                            need(abs(u['objective']-a['objective'])<1e-7 and
                                 abs(primal_violation(a)-primal_violation(u))<1e-10,'Table 6 metric')
    return output

def analyze(paths,numerical=False):
    cases=defaultdict(lambda:defaultdict(dict))
    same={}
    lookup={}
    tables=[]
    for run,(root,meta) in enumerate(verify_runs(paths)):
        need(sorted(map(tuple,meta['plan']))==list(it.product(range(5),range(5))))
        for s in range(5):
            tables.append(readgz(root/f'table6_{s}.json.gz'))
        for s,j in meta['plan']:
            tag=f's{s}_j{j}'
            d=readgz(root/(tag+'.json.gz'))
            need((d['run'],d['seed'],d['j'])==(run,s,j) and d['info']['steps']==60)
            need(d['info']['sigma']==[0.,2e-5,1e-4,5e-4,2e-3][j])
            need(same.setdefault((s,j),d['sha256'])==d['sha256'],'Sequence changed')
            need(len(d['reference']['steps'])==60 and max(max(v['kkt_residuals'].values()) for v in d['reference']['steps'])<=1e-8)
            if numerical:
                with np.load(root/(tag+'.npz'),allow_pickle=False) as files:rescore(d,files)
            lookup[tag]=dict(step_pct=100*d['info']['median_rel_step'],strict_interior=d['reference']['strictly_interior_count'])
            want=set(it.product((1,5,10,25),(1e-3,1e-5,1e-7,1e-9),(False,True)))
            for r in d['cases']:
                ct,eps,warm=r['ct'],r['eps'],r['warm']
                want.remove((ct,eps,warm))
                z=r['settings']
                need(z['check_termination']==ct and z['eps_abs']==z['eps_rel']==eps and bool(z['warm_starting'])==warm)
                need(len(r['attempts'])+r['unattempted']==60)
                need((r['init']=='solved') == bool(r['attempts']),'Bad initialization state')
                need(not r['unattempted'] or not r['attempts'] or not r['attempts'][-1]['ok'])
                for idx,row in enumerate(r['attempts']):
                    need(row['step']==idx and math.isfinite(row['ms']) and row['ms']>0)
                    if row['ok']:
                        need(row['code']==1 and row['passed']==(row['cost_error']<=1e-6 and row['primal']<=1e-7))
                cases[j,ct,eps][run,s][warm]=r
            need(not want)
    comparisons={f'j{j}_ct{ct}_eps{eps:g}':compare(legs) for (j,ct,eps),legs in sorted(cases.items())}
    return dict(numerical=numerical,cells=lookup,comparisons=comparisons,table6=audit_table6(tables,numerical))

if __name__=='__main__':print(json.dumps(analyze(sys.argv[1:4],'--numerical' in sys.argv),indent=2,allow_nan=False))
