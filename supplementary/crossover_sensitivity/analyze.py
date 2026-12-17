"""Audit all cold attempts, then estimate ratios on paired runs and seeds."""
from collections import Counter
from itertools import product
import sys,json,math,random
import numpy as np
from supplementary.common import readgz,verify_runs,need,fingerprint
from supplementary.statistical_analysis.paired import crossed
from repro_config import EXPECTED_SOLVERS as BACKENDS
FORMS=('sparse','condensed')
HORIZONS=range(8,25)

def validate_case(d,n,s,b,numerical=False):
    need((d['horizon'],d['seed'],d['run'])==(n,s,b))
    ref=d['reference']
    need(max(ref['kkt_residuals'].values())<=1e-8 and np.ptp(d['cost_offsets'])<1e-8)
    if numerical:
        from .__main__ import generate
        from repro_measurement import metrics,primal_violation
        matrices,w=generate(s,n,random.Random(8),0)
        need(w['input_sha256']==d['input_sha256'])
        need(math.isclose(w['reference']['objective'],ref['objective'],abs_tol=1.e-10))
    output={}
    for r in d['records']:
        form,name=r['form'],r['solver']
        need((form,name) not in output)
        warm=r['warmup']
        measured=r['attempts']
        need(len(measured)==7 and len(warm)==2)
        for x in warm+measured:
            need(x['ms']>0 and np.isfinite(x['ms']))
            if x['status']!='ok':continue
            v=np.asarray(r['vectors'][x['vector']])
            need(v.shape==((25 if form=='sparse' else 12)*n,) and np.isfinite(v).all())
            need(fingerprint(v)==x['vector'])
            if numerical:
                p=matrices[form]
                dense=matrices['condensed']
                u=v[-12*n:]
                m=metrics(*(p[k] for k in ('P','q','G','h','A','b')),v)
                cost=.5*u@dense['P_dense']@u+dense['q']@u
                dist=abs(cost-ref['objective'])/max(1.,abs(ref['objective']))
                need(abs(dist-x['cost_distance'])<1.e-10 and abs(primal_violation(m)-primal_violation(x))<1e-10)
                need(abs(max(abs(u[:12]-ref['first_control_N']))-x['first_force_err_N'])<1e-9)
        complete=r['integrity'] and all(x['status']=='ok' for x in measured+warm)
        need(complete==(r['status']=='ok'))
        row=dict(status=r['status'],complete=complete,
                 n_ok=sum(x['status']=='ok' for x in measured),screened=False)
        if complete:
            cost=max(v['cost_distance'] for v in measured)
            primal=max(max(v[k] or 0. for k in ['rel_ineq_violation','rel_eq_violation']) for v in measured)
            row.update(ms=float(np.median([v['ms'] for v in measured])),cost=cost,primal=primal,
                       screened=cost<=1e-6 and primal<=1e-7,
                       force_N=max(v['first_force_err_N'] for v in measured))
        output[form,name]=row
    need(set(output)==set(product(FORMS,BACKENDS)))
    for v in d['generator_ms'].values():
        need(len(v)==5 and np.isfinite(v).all() and min(v)>0)
    return output,{k:float(np.median(v)) for k,v in d['generator_ms'].items()}

def panels(table,gen,n,mode,roster=None,include_build=False):
    winner={f:Counter() for f in FORMS}
    times={f:np.zeros((3,5)) for f in FORMS}
    for b,s in product(range(3),range(5)):
        for form in FORMS:
            candidates={k:t['ms'] for (f,k),t in table[b,s,n].items()
                        if f==form and t[mode] and (roster is None or k in roster)}
            if not candidates:return None
            best=min(candidates,key=candidates.get)
            winner[form][best]+=1
            times[form][b,s]=candidates[best]+(gen[b,s,n][form] if include_build else 0)
    return dict(**crossed(times['condensed']/times['sparse']),winners=winner,
                typical_ms={f:float(np.median(t)) for f,t in times.items()})

def directions(seq):
    return [[n,n+1] for n in range(8,24)
            if n in seq and n+1 in seq and (seq[n]-1)*(seq[n+1]-1)<0]

def analyze(paths,numerical=False):
    table,gen,identity={},{},{}
    for b,(root,meta) in enumerate(verify_runs(paths)):
        need(sorted(map(tuple,meta['plan']))==list(product(HORIZONS,range(5))))
        for n,s in meta['plan']:
            d=readgz(root/f'n{n}_s{s}.json.gz')
            need(identity.setdefault((n,s),d['input_sha256'])==d['input_sha256'])
            table[b,s,n],gen[b,s,n]=validate_case(d,n,s,b,numerical)
    fixed={m:sorted(k for k in BACKENDS if all(row[f,k][m] for row in table.values() for f in FORMS))
           for m in ('complete','screened')}
    summary={}
    for m,keys in fixed.items():
        for key,group,build in [('available',None,False),('fixed',keys,False),('build_proxy',None,True)]+[('within_'+s,[s],False) for s in BACKENDS]:
            by_n={n:panels(table,gen,n,m,group,build) for n in HORIZONS}
            summary[m+'_'+key]=dict(curve=by_n,brackets=directions({n:p['median'] for n,p in by_n.items() if p}),
                ties=[n for n,p in by_n.items() if p and p['median']==1])
    totals={}
    for f,k in product(FORMS,BACKENDS):
        values=[v[f,k] for v in table.values()]
        totals[f+'_'+k]=dict(status=Counter(x['status'] for x in values),measured=len(values)*7,
                             successes=sum(x['n_ok'] for x in values),cells_passing=sum(x['screened'] for x in values))
    return dict(cells=len(table),reference_checked=numerical,attempts=len(table)*22*7,
                fixed=fixed,rosters=summary,totals=totals)

if __name__=='__main__':
    print(json.dumps(analyze(sys.argv[1:4],'--numerical' in sys.argv),indent=2,allow_nan=False))
