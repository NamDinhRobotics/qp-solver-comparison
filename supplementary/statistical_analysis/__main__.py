"""Independent replay of an eligible six-guard campaign, including raw numerical checks."""
from collections import defaultdict
from pathlib import Path
import argparse,csv,json,sys,math,os
from datetime import datetime
import numpy as np
from supplementary.common import need,save
from supplementary.suite import NAMES,source_hashes,digest
from supplementary.quiet import gates
from supplementary.crossover_sensitivity.analyze import analyze as crossover
from supplementary.matched_accuracy.analyze import analyze as matched
from supplementary.hotstart_validation.analyze import analyze as hotstart
from supplementary.robot_model_validation.analyze import summarize as robot
from supplementary.interface_ablation.analyze import analyze as interface
from supplementary.structured_solvers.analyze import summarize as structured
from .paired import crossed,DRAWS

def guards(path,group,run):
    tab=json.loads((path/'decision.json').read_text())
    need(tab['exit_code']==0 and tab['decision']=='eligible' and tab['argv'][-1]==str(run)
         and tab['argv'][-3]=='supplementary.'+group,'Guard failed or wrong group')
    with (path/'load.csv').open() as f:
        rows=list(csv.DictReader(f))
    wait=[x for x in rows if x['phase']=='wait']
    during=[x for x in rows if x['phase']=='measure']
    need(len(wait)>=24 and during and rows==wait+during)
    start,launch,end=[datetime.fromisoformat(tab[k]) for k in ('started','launch','ended')]
    timestamps=[datetime.fromisoformat(x['utc']) for x in rows]
    need(start < timestamps[0] and timestamps[len(wait)-1] <= launch < timestamps[len(wait)] and
         timestamps[-1] <= end and (launch-start).total_seconds()>=120,'Invalid guard time')
    active=timestamps[len(wait)-24:]
    need(all(4.90 <= (y-x).total_seconds() <= 7.0 for x,y in zip(active,active[1:])),
         'Missing guard observations')
    need((end-active[-1]).total_seconds()<7 and (active[23]-active[0]).total_seconds()>=114.9)
    for x in rows:
        vals=[float(x[k]) for k in ('cores_busy','cpu_busy','sibling_busy','ac','temp_mC','throttle_ms')]
        need(all(math.isfinite(z) and z>=0 for z in vals) and max(vals[1:3])<=1,'Invalid sample')
        a,b=gates(*vals)
        need(a==bool(int(x['quiet'])) and b==bool(int(x['valid'])),'Guard log contradiction')
    need(all(x['quiet']=='1' for x in wait[-24:]) and all(x['valid']=='1' for x in during),'Contaminated')
    return dict(start=tab['launch'],end=tab['ended'],cpu=tab['cpu'],siblings=tab['siblings'],
                wait_samples=len(wait),measure_samples=len(during),
                max_package_C=max(int(x['temp_mC']) for x in during)/1000.,
                max_other_cores=max(float(x['cores_busy'])-float(x['cpu_busy']) for x in during),
                max_sibling=max(float(x['sibling_busy']) for x in during),
                throttle_ms=sum(int(x['throttle_ms']) for x in during))

def verify(paths):
    checks=[]
    version=None
    for i,path in enumerate(paths):
        group='suite' if i<3 else 'hotstart_validation'
        checks.append(guards(path,group,i%3))
        if i<3:
            data=path/'data'
            receipt=json.loads((data/'receipt.json').read_text())
            need(receipt['source_sha256']==source_hashes(),'Source revision mismatch')
            if version is None:
                version=receipt['environment']
            need(version == receipt['environment'],'Version or host changed')
            expected=list(NAMES[2*i:]+NAMES[:2*i])
            need(receipt['run']==i and receipt['groups']==expected)
            need(receipt['environment']['affinity']==[checks[-1]['cpu']])
            for name in NAMES:
                part=receipt['completed'][name]
                need(part==json.loads((data/(name+'.receipt.json')).read_text()))
                need(datetime.fromisoformat(checks[-1]['start']).timestamp() <= part['start'] <
                     part['end'] <= datetime.fromisoformat(checks[-1]['end']).timestamp(),'Study outside guard')
                files={str(f.relative_to(data)) for f in (data/name).rglob('*')
                       if f.is_file() and f.suffix!='.so'}
                need(files and files==set(part['files']),'Artifact inventory mismatch')
                for rel,h in part['files'].items():
                    need(digest(data/rel)==h,'File digest mismatch '+rel)
    need(len({(c['cpu'],tuple(c['siblings'])) for c in checks})==1)
    order=sorted(checks,key=lambda v:v['start'])
    need(all(x['end']<=y['start'] for x,y in zip(order,order[1:])),'Overlapping runs')
    return checks

def s_intervals(dirs):
    out=defaultdict(dict)
    cells=defaultdict(dict)
    for run,root in enumerate(dirs):
        j=json.loads((root/'records.json').read_text())
        for case in j['cases']:
            for sol in j['solvers']:
                a=[x for x in case['attempts'] if x['solver']==sol]
                if all(x['eligible'] for x in a):
                    for field in ('solve_ms','cold_ms'):
                        cells[case['horizon'],sol,field][run,case['seed']]=float(np.median([x[field] for x in a if x['repeat']>=0]))
    for (n,solver,field),table in list(cells.items()):
        base=cells[n,'piqp',field]
        if len(table)==len(base)==15:
            k='N'+str(n) if n else 'WBC'
            out[k][solver+'_'+field]=crossed([[base[r,s]/table[r,s] for s in range(5)] for r in range(3)])
    return dict(out)

def robot_intervals(result):
    by_pose=result['by_pose_after_switch']
    out={}
    for s in result['after_switch']['order_screened']:
        m=[[p['solvers'][s]['run_medians_ms'][str(i)] for p in by_pose.values()] for i in range(3)]
        out[s]=crossed(m)
    return out

def regenerate(interface_dir,robot_dir):
    import problems
    import reference_qp
    import scipy.sparse as sp
    from supplementary.interface_ablation.__main__ import fingerprint,ext
    from supplementary.robot_model_validation.model import build
    from supplementary.robot_model_validation.protocol import FIELDS
    record=json.loads((interface_dir/'interface.json').read_text())
    for case in record['cases']:
        name=case['case']
        d=(problems.wbc_id(seed=0) if name=='wbc_id' else
           problems.srbd_mpc(int(name.split('_N')[1]),form='condensed',seed=0))
        P=sp.triu(d['P'],format='csc')
        G,h,A,rhs,q=[d[k] for k in ('G','h','A','b','q')]
        M=G if A is None else sp.vstack([G,A],format='csc')
        P.sort_indices()
        M.sort_indices()
        lo=np.full(len(h),-float(ext.OSQP_INFTY))
        lower=lo if A is None else np.r_[lo,rhs]
        upper=h if A is None else np.r_[h,rhs]
        raw=(P.indptr,P.indices,P.data,M.indptr,M.indices,M.data,q,lower,upper)
        need(fingerprint(raw)==case['csc_sha256'],'OSQP input mismatch')
        ref=reference_qp.solve(d,q)
        need(math.isclose(ref['optimum'],case['reference']['optimum'],abs_tol=1e-10,rel_tol=1e-12))
    saved=json.loads((robot_dir/'cases.json').read_text())
    new=build()
    need(new.keys()==saved.keys())
    for case,d in new.items():
        for f in FIELDS:
            need(np.array_equal(d[f],saved[case]['arrays'][f]),'Go2 input mismatch '+case+' '+f)


def main():
    ap=argparse.ArgumentParser()
    ap.add_argument('output',type=Path)
    ap.add_argument('guards',nargs=6,type=Path,help='suite 0..2 followed by hotstart 0..2')
    ap.add_argument('--numerical',action='store_true',help='regenerate inputs on the measurement stack and verify saved vectors')
    a=ap.parse_args()
    a.output.mkdir()
    def write(name,data):
        save(a.output/(name+'.json'),data)
        print('verified',name,flush=True)
    write('guards',verify(a.guards))
    write('provenance',dict(
        measured=json.loads((a.guards[0]/'data'/'receipt.json').read_text())['environment'],
        measurement_sources=source_hashes(),
        native_outputs=[{p.name:digest(p) for p in sorted((g/'data').glob('*.json'))}
                        for g in a.guards[3:]],
        receipts=[digest(g/'data'/'receipt.json') for g in a.guards[:3]],
        sensor_logs=[digest(g/'load.csv') for g in a.guards]))
    groups=[[d/'data'/name for d in a.guards[:3]] for name in NAMES]
    if a.numerical:
        regenerate(groups[0][0],groups[2][0])
    i=interface(groups[0]);write('interface',i)
    s=structured(groups[1],a.numerical);write('structured',s)
    r=robot(groups[2]);write('go2',r)
    h=hotstart([p/'data' for p in a.guards[3:]],a.numerical);write('hotstart',h)
    m=matched(groups[3],a.numerical);write('matched',m)
    c=crossover(groups[4],a.numerical);write('crossover',c)
    write('statistics',dict(draws=DRAWS,structured_piqp_over_solver=s_intervals(groups[1]),
        robot_ms=robot_intervals(r),other_intervals={
        'interface':'comparisons.paired_ratio.bootstrap95','matched':'comparisons.raw_reset_over_warm.ci95',
        'crossover':'rosters.curve.ci95','hotstart':'cases.seed0.records.pairs.block_bootstrap.ci95'}))
    save(a.output/'index.json',dict(numerical=a.numerical,sha256={p.name:digest(p) for p in sorted(a.output.glob('*.json'))}))
if __name__=='__main__':main()
