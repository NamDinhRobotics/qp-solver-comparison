"""Audit native per-step objectives and hot vs fresh perturbation pairs."""
import json,math,tempfile,sys
from pathlib import Path
import numpy as np
from supplementary.common import verify_runs,need
from supplementary.statistical_analysis.paired import block_ratio
from repro_measurement import latency
from repro_config import NATIVE_CONFIGURATIONS

def validate(row,n):
    a=row['attempts']
    need(row['n_expected']==n and len(a)==row['n_attempted']<=n and row['n_unattempted']==n-len(a))
    need(row['n_ok']==sum(x['ok'] for x in a) and row['n_failed']==len(a)-row['n_ok'])
    need(len(row['warmup'])<=3)
    valid=(len(a)==n==row['n_ok'] and len(row['warmup'])==3 and
           all(x['ok'] for x in row['warmup']+row['initialization']))
    need((row['status']=='ok')==valid,'Invalid complete flag')
    for x in a:
        if x['ok']:
            need(x['ms']>0 and np.isfinite([x['ms'],x['objective'],x['rel_violation']]).all())
    result=dict(ok=valid,n=n,n_ok=row['n_ok'],unattempted=row['n_unattempted'])
    if valid:
        ts=[x['ms'] for x in a]
        l=latency(ts)
        for k in ('median_ms','p99_ms','p95_ms'):need(math.isclose(l[k],row[k],rel_tol=1e-10),'native latency')
        result.update(median_ms=l['median_ms'],over_30ms=sum(t>30 for t in ts),
                      p99_ms=l['p99_ms'] if n>=100 else None)
    return result

def references(n,seed,meta,count):
    import problems,export_problems,reference_qp
    d=problems.srbd_mpc(n,form='condensed',seed=seed) if n else problems.wbc_id(seed=seed)
    q=d['q']
    with tempfile.TemporaryDirectory() as t:
        rec=export_problems.dump(Path(t)/meta['name'],d)
        need(meta['sha256']==rec['sha256'],'Regenerate on original numerical stack')
    def ref(g):
        s=reference_qp.solve(d,g)
        return dict(f=s['optimum'],kkt=max(s['kkt_residuals'].values()),active=s['active_inequalities'])
    return dict(cold=ref(q),changed=[ref(q*(1.+.001*np.sin(.1*k+np.arange(len(q))))) for k in range(3,3+count)])

def analyze(paths,numerical=False):
    checks=[]
    hashes=set()
    for d,meta in verify_runs(paths):
        seed=meta['seed']
        need(seed==meta['run'] and meta['warmup']==3)
        hashes.add(meta['binary_sha256'])
        n=100 if seed==0 else 10
        need(len(meta['inputs'])==5)
        for size,f in zip((10,20,30,40,0),meta['inputs']):
            name=f'srbd_mpc_condensed_N{size}' if size else 'wbc_id'
            need(f['name']==name+'.txt' and f['seed']==seed)
            rows=json.loads((d/(name+'.json')).read_text())
            need(len(rows)==6 and all(z['instance']==name for z in rows))
            rec={z['solver']:z for z in rows}
            need(set(rec)==set(NATIVE_CONFIGURATIONS))
            stats={s:validate(v,n) for s,v in rec.items()}
            lookup=references(size,seed,f,n) if numerical else None
            for preset in ['qpOASES','qpOASES_mpc']:
                key=preset+'_hotstart'
                hot=rec[key]
                fresh=hot['paired_reset']
                a,b=hot['attempts'],fresh['attempts']
                fstats=validate(fresh,n)
                need(len(hot['initialization'])==1)
                need(all(x['linear_term_index']==k for batch in [a,b] for k,x in enumerate(batch,3)))
                pairs=[(x,y) for x,y in zip(a,b) if x['ok'] and y['ok']]
                need(len(pairs)==hot['pair_quality']['n_paired'])
                for x,y in pairs:
                    dist=abs(x['objective']-y['objective'])/max(1.,abs(y['objective']))
                    need(math.isclose(dist,x['rel_objective_difference'],abs_tol=1.e-13))
                complete=(len(pairs)==n and stats[key]['ok'] and fstats['ok'])
                need(complete==hot['pair_quality']['complete'])
                metrics=dict(n_paired=len(pairs),complete=complete)
                if pairs:
                    metrics.update(max_objective_difference=max(x['rel_objective_difference'] for x,y in pairs),
                                   max_primal_difference=max(x['primal_linf_difference'] for x,y in pairs),
                                   max_violation=max(max(x['rel_violation'],y['rel_violation']) for x,y in pairs))
                if complete:
                    metrics['paired_pass']=metrics['max_objective_difference']<=1e-6 and metrics['max_violation']<=1e-7
                    metrics['fresh_over_hot']=fstats['median_ms']/stats[key]['median_ms']
                    if n==100:
                        metrics['block_bootstrap']=block_ratio([v['ms'] for v in b],[v['ms'] for v in a])
                    if lookup:
                        def err(x,r):return abs(x['objective']-r['f'])/max(1.,abs(r['f']))
                        metrics['vs_reference']=max(err(x,r) for batch in (a,b) for x,r in zip(batch,lookup['changed']))
                        metrics['cold_vs_reference']=max((err(x,lookup['cold']) for x in rec[preset]['attempts'] if x['ok']),default=None)
                stats[key].update(pairs=metrics,paired_fresh=fstats)
            checks.append(dict(seed=seed,name=name,records=stats,reference=lookup))
    need(len(hashes)==1,'Native binary changed')
    return dict(binary_sha256=hashes.pop(),reference_checked=numerical,cases=checks)

if __name__=='__main__':
    print(json.dumps(analyze(sys.argv[1:4],'--numerical' in sys.argv),indent=2,allow_nan=False))
