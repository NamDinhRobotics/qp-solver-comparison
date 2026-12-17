"""Second reader for the portable evidence. Only Python standard library. Never times a solve."""
from collections import Counter, defaultdict
from itertools import product
from math import isclose
from statistics import median
from hashlib import sha256
from pathlib import Path
import argparse, csv, json, gzip

def check(test, msg='Evidence inconsistency'):
    if not test:
        raise ValueError(msg)

def read(p):
    return json.loads(gzip.decompress(p.read_bytes()) if p.suffix=='.gz' else p.read_bytes())

def same(x,y):
    check(isclose(x,y,abs_tol=1e-12,rel_tol=1e-10), f'{x} differs from {y}')

def review(root,agg):
    audit={}
    sources=(root/'SHA256SUMS').read_text().splitlines()
    for line in sources:
        h,rel=line.split('  ',1)
        check(sha256((root/rel).read_bytes()).hexdigest()==h,rel)
    index=read(agg/'index.json')
    check(index['numerical'])
    for name,sha in index['sha256'].items():
        check(sha256((agg/name).read_bytes()).hexdigest()==sha,name)
    audit['digest_counts']=[len(sources),len(index['sha256'])]
    suite=[root/f'suite-{i}'/'data' for i in range(3)]
    hot=[root/f'hot-{i}'/'data' for i in range(3)]
    by_group={}
    for d in suite+hot:
        key=d.parent.name
        dec=read(d.parent/'decision.json')
        check(dec['decision']=='eligible' and dec['exit_code']==0)
        with (d.parent/'load.csv').open() as f:
            logs=list(csv.DictReader(f))
        waits=[v for v in logs if v['phase']=='wait']
        active=[v for v in logs if v['phase']=='measure']
        check(len(waits)>=24 and active and len(waits)+len(active)==len(logs))
        for v in waits[-24:]+active:
            total,own,sibling,ac,temp,throttle=map(float,(v[k] for k in
                ['cores_busy','cpu_busy','sibling_busy','ac','temp_mC','throttle_ms']))
            check(ac==1 and throttle==0 and 0<temp<90000 and total-own<1 and sibling<.25)
            if v['phase']=='wait':
                check(temp<80000 and total<.8 and max(own,sibling)<.12)
        by_group[key]=len(active)
    audit['G7_sensor_samples']=by_group

    c=read(agg/'crossover.json')
    speed={}
    ok=Counter()
    attempts=0
    for r,d in enumerate(suite):
        for n,s in product(range(8,25),range(5)):
            obj=read(d/'crossover_sensitivity'/f'n{n}_s{s}.json.gz')
            check(len(obj['records'])==22)
            for rec in obj['records']:
                a=rec['attempts']
                check(len(a)==7 and len(rec['warmup'])==2)
                attempts+=len(a)
                ok.update(v['status'] for v in a)
                if not all(v['status']=='ok' for v in a+rec['warmup']):continue
                speed[r,n,s,rec['form'],rec['solver']]=median(v['ms'] for v in a)
    check(attempts==c['attempts']==39270)
    fixed=set.intersection(*[{k[-1] for k in speed if k[:-1]==key}
        for key in product(range(3),range(8,25),range(5),('sparse','condensed'))])
    check(sorted(fixed)==c['fixed']['complete'])
    names={k[-1] for k in speed}
    for mode,subset in [('complete_available',names),('complete_fixed',fixed)]:
        for n in range(8,25):
            ratios=[]
            for r,s in product(range(3),range(5)):
                def best(form):
                    return min(speed[r,n,s,form,b] for b in subset if (r,n,s,form,b) in speed)
                ratios.append(best('condensed')/best('sparse'))
            same(median(ratios),c['rosters'][mode]['curve'][str(n)]['median'])
    audit['G1']={'calls':attempts,'status':ok,'fixed':sorted(fixed),'checked_ratios':34}

    m=read(agg/'matched.json')
    trace=defaultdict(dict)
    status=Counter()
    skipped=0
    table6=Counter()
    for r,d in enumerate(suite):
        p=d/'matched_accuracy'
        for s,j in product(range(5),range(5)):
            t=read(p/f's{s}_j{j}.json.gz')
            check(len(t['cases'])==32)
            for leg in t['cases']:
                a=leg['attempts']
                skipped+=leg['unattempted']
                status.update(v['status'] for v in a)
                check(len(a)+leg['unattempted']==60)
                name=f"j{j}_ct{leg['ct']}_eps{leg['eps']:g}"
                trace[name][r,s,leg['warm']]=a
        for s in range(5):
            t=read(p/f'table6_{s}.json.gz')
            for group in ('sparse','wbc'):
                for solver,both in t[group]['rows'].items():
                    for z in both.values():
                        check(solver not in z['reference_solvers'])
                        table6.update(v['status'] for v in z['attempts'])
    check(len(trace)==80 and sum(status.values())+skipped==144000 and sum(table6.values())==3300)
    qualified=[]
    for k,values in trace.items():
        check(len(values)==30)
        valid=all(len(seq)==60 and all(v['ok'] and v['primal']<=1e-7 and v['cost_error']<=1e-6 for v in seq)
                  for seq in values.values())
        v=m['comparisons'][k]
        check(v['eligible']==valid)
        if valid:
            qualified.append(k)
            med={key:median(i['ms'] for i in seq) for key,seq in values.items()}
            same(median(med[r,s,False]/med[r,s,True] for r,s in product(range(3),range(5))),v['screened_ratio'])
        else:check(v.get('screened_ratio') is None)
    audit['G2']={'status':status,'skipped':skipped,'qualified':qualified,'table6':table6}

    i=read(agg/'interface.json')
    pairs=defaultdict(list)
    good=0
    for d in suite:
        for item in read(d/'interface_ablation'/'interface.json')['cases']:
            for rd in item['rounds']:
                if rd['index']<0:continue
                tm={z['path']:z['ms'] for z in rd['rows'] if z['paired'] and z['ok']}
                good+=len(tm)
                for k in i['cases'][item['case']]['comparisons']:
                    a,b=k.split('_over_')
                    if a in tm and b in tm:pairs[item['case'],k].append(tm[a]/tm[b])
    for (case,label),ratios in pairs.items():
        comp=i['cases'][case]['comparisons'][label]
        if comp:
            check(len(ratios)==60)
            same(median(ratios),comp['paired_ratio']['median'])
    audit['G3']={'good_calls':good,'contrasts':len(pairs)}

    native=read(agg/'hotstart.json')
    count=0
    for rec in native['cases']:
        file=hot[rec['seed']]/(rec['name']+'.json')
        for path in read(file):
            if 'paired_reset' not in path:continue
            a,b=path['attempts'],path['paired_reset']['attempts']
            check(len(a)==len(b)==(100 if rec['seed']==0 else 10))
            for j,(x,y) in enumerate(zip(a,b),3):
                check(x['linear_term_index']==y['linear_term_index']==j)
                if x['ok'] and y['ok']:
                    count+=1
                    same(x['rel_objective_difference'],abs(x['objective']-y['objective'])/max(1,abs(y['objective'])))
            info=rec['records'][path['solver']]
            if info['ok']:
                times=sorted(x['ms'] for x in a)
                same(median(times),info['median_ms'])
                check(sum(t>30 for t in times)==info['over_30ms'])
                if len(times)==100:same(times[98],info['p99_ms'])
    audit['G4']={'paired_successes':count}
    s=read(agg/'structured.json')['tables']
    results=defaultdict(Counter)
    for d in suite:
        for case in read(d/'structured_solvers'/'records.json')['cases']:
            n=('N'+str(case['horizon'])) if case['horizon'] else 'WBC'
            for row in case['attempts']:
                if row['repeat']<0:continue
                v=results[n,row['solver']]
                v['attempted']+=1
                v['success']+=int(row['ok'])
                v['pass']+=int(row['eligible'])
    for (n,k),v in results.items():
        check(v['attempted']==225 and v['success']==s[n][k]['n_ok'] and v['pass']==s[n][k]['n_eligible'])
    check(len(results)==25)
    audit['G5']={'configurations':len(results),'attempts':sum(v['attempted'] for v in results.values())}
    g=read(agg/'go2.json')
    totals=Counter()
    for d in suite:
        with (d/'robot_model_validation'/'attempts.jsonl').open() as fh:
            for line in fh:
                x=json.loads(line)
                if x['index']<0:continue
                totals['measured_slots']+=1
                totals['n_ok']+=int(x['status']=='ok')
                totals['n_quality_pass']+=int(x['quality_pass'])
                totals['switch_slots']+=int(x['series']!='controls' and x['step']>0)
    check(totals['switch_slots']==15840 and totals['measured_slots']==19305)
    for k,v in totals.items():check(v==g[k])
    audit['G6']=totals
    return audit

if __name__=='__main__':
    ap=argparse.ArgumentParser()
    ap.add_argument('evidence',type=Path)
    ap.add_argument('results',type=Path)
    a=ap.parse_args()
    print(json.dumps(review(a.evidence,a.results),indent=2))
