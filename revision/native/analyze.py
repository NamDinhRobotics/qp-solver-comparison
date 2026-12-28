"""Read-only analysis of guarded native experiments and their numeric evidence."""
import argparse
import csv
import hashlib
import json
import statistics as st
from collections import Counter, defaultdict
from pathlib import Path

import numpy as np

from .design import (SOLVERS, MODES, PHASES, BITS, ROOT, REPO, ALL, PIVOT,
                     digest, require, specs, dtype, inputs, sequence, payload,
                     check_plan, sources)
from .quality import case, quantiles, screen, PRIMAL, OBJECTIVE
from supplementary.quiet import gates


CPU_GROUP = {'sweep': 'sweep', 'ablate': 'ablate', 'tail-fast': 'tails', 'tail-hot': 'tails'}


def validate_cpu_map(cpu_map):
    require(isinstance(cpu_map, dict) and set(cpu_map)==set(CPU_GROUP.values()),
            'declare exactly sweep, ablate and tails')
    require(all(type(cpu) is int and cpu>=0 for cpu in cpu_map.values()),
            'logical CPUs must be nonnegative integers')
    return dict(cpu_map)


def parse_cpu_map(value):
    mapping = {}
    for pair in value.split(','):
        key, sep, cpu = pair.partition('=')
        require(sep and cpu.isascii() and cpu.isdigit() and key not in mapping,
                'expected a single nonnegative CPU per group')
        mapping[key] = int(cpu)
    return validate_cpu_map(mapping)


def campaign(recordings, cpu_map=None):
    """Check all assignments before reading solution archives or creating output."""
    require(bool(recordings), 'no recordings')
    explicit = cpu_map is not None
    if explicit:
        cpu_map = validate_cpu_map(cpu_map)
    first = recordings[0][1]
    affinity = first['environment']['affinity']
    reference = (first['build']['binary'], first['run'], first.get('pace','continuous'))
    observed = {}
    for _,meta,guard in recordings:
        phase = meta['phase']
        require(phase in CPU_GROUP, 'unknown native phase')
        group = CPU_GROUP[phase]
        identity = (meta['build']['binary'], meta['run'], meta.get('pace','continuous'))
        require(reference==identity, 'mixed executable, run or release policy')
        current = meta['environment']['affinity']
        if not explicit:
            require(current==affinity, 'mixed CPU affinity without an explicit --cpu-map')
        # Preserve standalone diagnostic smoke tests without an eligible guard.
        # A CPU declaration, including one for smoke tests, must be verifiable.
        if guard['state']=='unverified_smoke':
            require(meta['smoke'] and not explicit, 'CPU assignment needs a verified guard')
            continue
        cpu = guard['cpu']
        require(guard['state']=='eligible' and type(cpu) is int and cpu>=0 and current==[cpu],
                'guard CPU and affinity disagree')
        if explicit:
            require(cpu==cpu_map[group], f'{phase} used CPU {cpu}, expected CPU {cpu_map[group]}')
        require(observed.setdefault(group,cpu)==cpu, 'mixed CPUs within '+group)
    if not explicit:
        require(len(set(observed.values()))<=1, 'a common CPU is required')
        cpu = next(iter(observed.values()), None)
        cpu_map = {k:cpu for k in ('sweep','ablate','tails')}
    return reference, cpu_map


def load_json(path):
    return json.loads(path.read_text())


def save(path,data):
    with path.open('x') as f:
        json.dump(data,f,allow_nan=False,indent=2)
        f.write('\n')


def csvfile(path,rows):
    if not rows:
        return
    with path.open('x',newline='') as f:
        writer=csv.DictWriter(f,fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def resolve(base, allow_smoke):
    """Reject excluded attempts, incomplete waiting periods and invalid observations."""
    if (base/'accepted.txt').is_file():
        trial=(base/'accepted.txt').read_text().strip()
        require(trial.startswith('try-') and trial[4:].isdigit(),'invalid accepted attempt')
        base=base/trial
    d=base if (base/'manifest.json').exists() else base/'data'
    manifest=load_json(d/'manifest.json')
    require(manifest['smoke']==allow_smoke,'smoke and full runs are separate')
    guard_root=d.parent
    if (d.parent/'plan.json').exists() and (d.parent.parent/'decision.json').exists():
        jobs=dict(load_json(d.parent/'plan.json'))
        require(d.name in jobs and 'revision.native' in jobs[d.name], 'invalid batch plan')
        guard_root=d.parent.parent
    if not (guard_root/'decision.json').exists() and allow_smoke:
        return d,manifest,dict(state='unverified_smoke')
    result=load_json(guard_root/'decision.json')
    require(result['state']=='eligible' and result['exit_code']==0,'excluded guard')
    with (guard_root/'load.csv').open() as f:
        observations=list(csv.DictReader(f))
    waits=[x for x in observations if x['phase']=='wait']
    measured=[x for x in observations if x['phase']=='measure']
    require(waits+measured==observations and len(waits)>=24 and bool(measured),'bad guard phases')
    for x in waits[-24:]+measured:
        v=[float(x[k]) for k in ('cores_busy','cpu_busy','sibling_busy','ac','temp_mC','throttle_ms')]
        q,ok=gates(*v)
        require(not int(x['external_gpu']),'external GPU process')
        if x['phase']=='wait':
            require(q and int(x['quiet'])==1,'invalid quiet interval')
        else:
            require(ok and int(x['valid'])==1,'load or thermal contamination')
    require(manifest['environment']['affinity']==[result['cpu']],'CPU affinity mismatch')
    khz=[int(x['cpu_kHz']) for x in measured]
    guard=dict(state=result['state'],cpu=result['cpu'],governor=result['governor'],
               load_sha256=digest(guard_root/'load.csv'),
               decision_sha256=digest(guard_root/'decision.json'),
               measured_samples=len(measured),
               observed_cpu_kHz=[min(khz),st.median(khz),max(khz)],
               observed_peak_mC=max(int(x['temp_mC']) for x in measured))
    return d,manifest,guard


def raw_cases(d,meta):
    require(meta['schema']==1 and meta['sources']==sources(),'version or source mismatch')
    require(meta['solvers']==list(SOLVERS) and meta['modes']==list(MODES),'adapter layout')
    for name,sha in meta['build']['sources'].items():
        if name=='eiquadprog-fast.cpp':
            continue
        p=REPO/'supplementary/structured_solvers/swift.c' if name=='swift.c' else ROOT/name
        require(digest(p)==sha,'changed native source '+name)
    phase=meta['phase']
    planned=list(specs(phase,meta['run'],meta['slot'],meta['smoke']))
    require(len(meta['cases'])==len(planned),'missing or extra cases')
    for (spec, plan),record in zip(planned,meta['cases']):
        require(all(record[k]==v for k,v in spec.items()),'unexpected case')
        require(record['file']==spec['name']+'.npz','file name')
        p=d/record['file']
        require(digest(p)==record['sha256'],'archive hash mismatch '+p.name)
        with np.load(p,allow_pickle=False) as f:
            a={k:f[k] for k in f.files}
        n=spec['n']
        hot=phase=='tail-hot'
        rows=a['rows']
        require(rows.dtype==dtype(n,hot),'record layout')
        check_plan(rows,plan)
        successful=rows['ok']==1
        expected_status=np.isin(rows['method'],[0,1]).astype(int)
        require(np.all(rows['status'][successful]==expected_status[successful]),
                'success flag and API status disagree')
        require(np.all(rows['total_ns'][successful]>0),'successful row without a measurement')
        require(len(rows)==record['calls'] and (rows['index']>=0).sum()==record['attempts']
                and rows['ok'][rows['index']>=0].sum()==record['successful'],'count mismatch')
        require(hashlib.sha256(payload(a,plan,n,hot)).hexdigest()==record['input_sha256'],
                'raw input digest')
        expected=inputs(n,spec['seed'],spec['yaw'])
        if hot:
            expected['g']=sequence(a['q'],len(rows))
        pace=meta.get('pace','continuous')
        require(pace in ('continuous','periodic','recovery'),'unknown cadence')
        extra={'rows'}
        if pace!='continuous':
            extra.add('schedule_ns')
            sched=a['schedule_ns']
            require(sched.shape==(len(rows),3) and (sched>=0).all(),'invalid schedule')
            elapsed=np.maximum(rows['total_ns'][:-1],0)
            if phase.startswith('tail-'):
                delay=np.full(len(elapsed),30000000 if n else 1000000,dtype=np.int64)
                if pace=='recovery':
                    delay=np.maximum(delay,2*elapsed)
                if n:
                    release=rows['index'][1:]
                    cool=after_cooldown(release)
                    delay[cool]=np.maximum(delay[cool],elapsed[cool])+750000000
            else:
                delay=elapsed+np.maximum(elapsed,2000000)
            require(np.array_equal(np.r_[0,delay],sched[:,0]),'unexpected pacing policy')
            require((sched[:,1]>=sched[:,0]).all(),'early release')
        require(set(a)==set(expected)|extra,'unexpected archive fields')
        for k,b in expected.items():
            require(a[k].shape==b.shape and np.allclose(a[k],b,rtol=2e-11,atol=2e-11),
                    p.name+' input regeneration '+k)
        yield record,a


def summary_curve(data):
    """Ratios use one paired case at a time. Report median and observed range
    across seeds, not an interval purporting to generalize across robots."""
    rows=[]
    by=defaultdict(list)
    for item in data:
        by[(item['n'],bool(item['yaw']))].append(item)
    for (n,changed),cases in sorted(by.items()):
        for mode in MODES[:3]:
            groups=[{g['method']:g for g in case_['groups'] if g['mode']==mode}
                    for case_ in cases]
            for pool,sp,co in [
                    ('piqp_only',('PIQP_sparse',),('PIQP_dense',)),
                    ('before',('PIQP_sparse','qpSWIFT_sparse'),('PIQP_dense','qpOASES_mpc')),
                    ('after',('PIQP_sparse','qpSWIFT_sparse'),('PIQP_dense','qpOASES_mpc','qpmad','eiquadprog'))]:
                for gate in ('primary','plus_0p01N','shifted_cost'):
                    def eligible(g):
                        if g['prelude_pass']!=g['prelude_calls']:
                            return False
                        if gate=='shifted_cost':
                            return g.get('shifted_pass',0)==g['measured']
                        return g['eligible'] and (gate=='primary' or g.get('first_0p01N_pass',0)==g['measured'])
                    winners=[[],[]]
                    timings=[[],[]]
                    ratios=[]
                    for methods in groups:
                        pair=[]
                        for team in (sp,co):
                            candidates=[(methods[k]['total_ms']['median'],k) for k in team if eligible(methods[k])]
                            if candidates:
                                pair.append(min(candidates))
                        if len(pair)!=2:
                            continue
                        for i,(ms,k) in enumerate(pair):
                            winners[i].append(k)
                            timings[i].append(ms)
                        ratios.append(pair[0][0]/pair[1][0])
                    med=lambda x: st.median(x) if x else None
                    label=lambda xs: ','.join(f'{k}:{v}' for k,v in sorted(Counter(xs).items()))
                    rows.append(dict(n=n,alternate_yaw=changed,mode=mode,pool=pool,screen=gate,
                                     cells=len(groups),paired=len(ratios),
                                     sparse=label(winners[0]),condensed=label(winners[1]),
                                     sparse_ms=med(timings[0]),condensed_ms=med(timings[1]),
                                     sparse_over_condensed=med(ratios),
                                     minimum=min(ratios,default=None),maximum=max(ratios,default=None)))
    return rows


def crossings(curves):
    results=[]
    for mode in MODES[:3]:
        for pool in ('piqp_only','before','after'):
            for screen in ('primary','plus_0p01N','shifted_cost'):
                cells=[r for r in curves if r['mode']==mode and r['pool']==pool
                       and r['screen']==screen and not r['alternate_yaw']]
                available=lambda x: x['cells']==3 and x['paired']==3
                ties=[x['n'] for x in cells if available(x) and x['sparse_over_condensed']==1.]
                changes=[[a['n'],b['n']] for a,b in zip(cells,cells[1:])
                         if available(a) and available(b)
                         and (a['sparse_over_condensed']-1.)*(b['sparse_over_condensed']-1.)<0]
                results.append(dict(mode=mode,pool=pool,screen=screen,ties=ties,sign_changes=changes,
                                    incomplete=[x['n'] for x in cells if not available(x)]))
    return results


def ablation(data):
    """Each single switch is seen from both presets, plus local interactions."""
    by=defaultdict(dict)
    for item in data:
        for g in item['groups']:
            require(g['mask'] not in by[item['n']],'duplicate mask')
            by[item['n']][g['mask']]=g
    settings=[]
    pairs=[]
    for n,masks in sorted(by.items()):
        for mask,g in sorted(masks.items()):
            settings.append(dict(n=n,mask=mask,fields_at_mpc=' '.join(name for bit,name in enumerate(BITS)
                                                                      if mask & (1<<bit)),
                                 calls=g['measured'],passes=g['pass_count'],codes=json.dumps(g['codes']),
                                 nWSR=json.dumps(g['nWSR']),nWSR_median=g['iterations'].get('median'),
                                 api_ms=g['api_ms'].get('median'),total_ms=g['total_ms'].get('median'),
                                 obj_rel_max=g['quality_max'].get('relative_objective_distance'),
                                 primal_rel_max=g['quality_max'].get('relative_violation')))
        for base,label in [(0,'default'),(ALL,'mpc'),(PIVOT,'default_with_inactive_bounds'),
                           (ALL^PIVOT,'mpc_with_lower_bounds')]:
            if base not in masks:
                continue
            for bit,name in enumerate(BITS):
                change=base^(1<<bit)
                if change not in masks:
                    continue
                a,b=masks[base],masks[change]
                valid=a['eligible'] and b['eligible']
                pairs.append(dict(n=n,background=label,toggle=name,base_mask=base,new_mask=change,
                                  valid=valid,
                                  api_base_over_new=a['api_ms']['median']/b['api_ms']['median'] if valid else None,
                                  total_base_over_new=a['total_ms']['median']/b['total_ms']['median'] if valid else None,
                                  base_nWSR=a['iterations'].get('median'),new_nWSR=b['iterations'].get('median')))
    return settings,pairs


def after_cooldown(index):
    """First release following a scheduled cooling break in a paced MPC tail."""
    return (index > 0) & (index % 100 == 0)


def tail_diagnostics(item, raw, metrics):
    """Keep primary counts intact. Assess the release pattern separately."""
    group, = item['groups']
    rows = raw['rows']
    measured = rows['index'] >= 0
    interval = raw['schedule_ns'][:, 1] / 1e6
    period = group['deadline_ms']
    passing = screen(metrics, len(rows))
    late = rows['total_ns'] > period * 1e6
    attempted = rows['total_ns'] >= 0
    cooled = after_cooldown(rows['index']) if item['n'] else np.zeros(len(rows), bool)

    def summarize(mask):
        take = mask & attempted
        times = quantiles(rows['total_ns'][take] / 1e6)
        return dict(n=item['n'], method=group['method'], calls=int(mask.sum()),
                    attempts=int(take.sum()), passed=int((mask & passing).sum()),
                    total_over=int((take & late).sum()),
                    miss_or_unusable=int((mask & (late | ~passing)).sum()),
                    deadline_ms=period,
                    total_ms_median=times.get('median'), total_ms_p99=times.get('p99'),
                    total_ms_p999=times.get('p999'), total_ms_max=times.get('max'),
                    interval_ms_median=float(np.median(interval[mask])),
                    interval_ms_max=float(interval[mask].max()))

    sensitivity = []
    if cooled.any():
        sensitivity = [dict(subset=name, **summarize(measured & sub)) for name, sub in
                       [('first_after_break', cooled), ('other', ~cooled)]]
    blocks = []
    block = rows['index'] // 100
    for number in np.unique(block[measured]):
        mask = block == number
        blocks.append(dict(block=int(number), follows_break=bool((cooled & mask).any()),
                           **summarize(mask)))
    for table in [blocks, sensitivity]:
        if not table:
            continue
        for key, k in [('calls', 'measured'), ('attempts', 'attempted'), ('passed', 'pass_count'),
                       ('total_over', 'total_over'), ('miss_or_unusable', 'miss_or_unusable')]:
            require(sum(v[key] for v in table) == group[k], 'tail subgroup mismatch ' + key)
    return sensitivity, blocks


def collect(out, paths, complete=False, smoke=False, cpu_map=None):
    recordings = [resolve(path,smoke) for path in paths]
    common, assignment = campaign(recordings, cpu_map)
    out.mkdir()
    save(out/'build.json',recordings[0][1]['build'])
    stats=defaultdict(list)
    cooldown=[]
    tail_blocks=[]
    seen=set()
    origins=[]
    for d,meta,guard in recordings:
        phase=meta['phase']
        origins.append(dict(phase=phase,slot=meta['slot'],guard=guard,schedule=meta.get('schedule'),
                            binary=meta['build']['binary'],run=meta['run'],pace=meta.get('pace','continuous'),
                            manifest_sha256=digest(d/'manifest.json'),environment=meta['environment']))
        for rec,raw in raw_cases(d,meta):
            key=rec['name']
            require(key not in seen, 'duplicate '+key)
            seen.add(key)
            print('checking',key,flush=True)
            item,metrics=case(raw,rec)
            item['cpu']=guard.get('cpu')
            if phase.startswith('tail-'):
                prelude = raw['rows']['index'] < 0
                passing = screen(metrics, len(raw['rows']))
                item['startup'] = [
                    dict(index=int(r['index']), status=int(r['status']),
                         nWSR=int(r['iterations']) if phase=='tail-hot' else None,
                         total_ms=float(r['total_ns']/1e6) if r['total_ns']>=0 else None,
                         passed=bool(ok))
                    for r,ok in zip(raw['rows'][prelude], passing[prelude])]
            if 'schedule_ns' in raw:
                delays=raw['schedule_ns'][raw['rows']['index']>=0]
                item['schedule_ms']={
                    field:{'min':float(col.min()/1e6),'median':float(np.median(col)/1e6),
                           'max':float(col.max()/1e6)}
                    for field,col in zip(('target','interval','wait'),delays.T)}
                if phase.startswith('tail-'):
                    sensitivity, blocks = tail_diagnostics(item, raw, metrics)
                    cooldown.extend(sensitivity)
                    tail_blocks.extend(blocks)
            stats[phase].append(item)
            # Scalars are recomputed from the original raw rows. Compact
            # per-case summaries suffice because the .npz retains each x.
            del raw,metrics
    expected={s['name'] for phase in PHASES for s,_ in specs(phase,common[1],None,smoke)}
    if complete:
        require(seen==expected and not smoke,'missing cases or smoke profile')
    counts={}
    for phase,items in stats.items():
        groups=[g for item in items for g in item['groups']]
        counts[phase]={k:sum(g[k] for g in groups) for k in
                       ('measured','attempted','successful','pass_count','prelude_calls','prelude_pass')}
    save(out/'cases.json',stats)
    report=dict(schema=1,recordings=origins,binary=common[0],run=common[1],smoke=smoke,pace=common[2],
                cpu_policy='explicit' if cpu_map is not None else 'single', cpu_map=assignment,
                missing=sorted(expected-seen),counts=counts,
                primal_threshold=PRIMAL,objective_threshold=OBJECTIVE,
                audit_sources={p.name:digest(p) for p in (ROOT/'analyze.py',ROOT/'quality.py',REPO/'reference_qp.py')})
    def label(rows, group):
        for r in rows:
            r['cpu']=assignment[group]
        return rows
    if 'sweep' in stats:
        curve=label(summary_curve(stats['sweep']), 'sweep')
        csvfile(out/'crossover.csv',curve)
        report['crossings']=label(crossings(curve),'sweep')
        force=[dict(n=item['n'],seed=item['seed'],yaw=item['yaw'],**row)
               for item in stats['sweep'] for row in item['paired_forces']]
        csvfile(out/'force_pairs.csv',label(force,'sweep'))
        report['paired_forces']=[]
        for mode in MODES[:3]:
            for rule in ('PIQP','fastest'):
                valid=[r for r in force if r['selection']==rule and r['mode']==mode and not r['yaw']]
                report['paired_forces'].append(dict(mode=mode,selection=rule,cells=len(valid),
                    pairs=sum(x['pairs'] for x in valid),
                    max_u_N=max((x['vector_max_N'] for x in valid),default=None),
                    max_first_N=max((x['first_max_N'] for x in valid),default=None)))
        flat=[]
        for item in stats['sweep']:
            for g in item['groups']:
                field=lambda k:g['quality_max'].get(k)
                flat.append(dict(n=item['n'],seed=item['seed'],yaw=item['yaw'],mode=g['mode'],
                                 method=g['method'],eligible=g['eligible'],attempts=g['attempted'],
                                 pass_count=g['pass_count'],total_ms=g['total_ms'].get('median'),
                                 build_ms=g['build_ms'].get('median'),api_ms=g['api_ms'].get('median'),
                                 objective=field('relative_objective_distance'),
                                 violation=field('relative_violation'),force_N=field('force_inf_N'),
                                 first_N=field('first_force_inf_N')))
        csvfile(out/'solver_cells.csv',label(flat,'sweep'))
        label(report['paired_forces'],'sweep')
    if 'ablate' in stats:
        settings,pairs=ablation(stats['ablate'])
        csvfile(out/'settings.csv',label(settings,'ablate'))
        csvfile(out/'contrasts.csv',label(pairs,'ablate'))
        report['key_options']=[r for r in settings if r['mask'] in (0,ALL,PIVOT,ALL^PIVOT)]
    tails=[]
    for phase in ('tail-fast','tail-hot'):
        for item in stats.get(phase,[]):
            g,=item['groups']
            row=dict(n=item['n'],method=g['method'],attempted=g['attempted'],success=g['successful'],
                     passed=g['pass_count'],deadline_ms=g['deadline_ms'],over=g['total_over'],
                     api_over=g['api_over'],miss_or_unusable=g['miss_or_unusable'])
            for timer in ('total_ms','api_ms'):
                for k in ('median','p99','p999','max'):
                    row[timer+'_'+k]=g[timer].get(k)
            tails.append(row)
            if phase=='tail-hot':
                report['hot_quality']=g['quality_max']
                report['hot_reference_spots']=item['independent_spots']
    csvfile(out/'deadlines.csv',label(tails,'tails'))
    csvfile(out/'cooldown.csv',label(cooldown,'tails'))
    csvfile(out/'tail_blocks.csv',label(tail_blocks,'tails'))
    report['cooldown']=cooldown
    report['deadlines']=tails
    save(out/'summary.json',report)
    files = sorted(p for p in out.iterdir() if p.is_file())
    with (out/'SHA256SUMS').open('x') as f:
        for p in files:
            f.write(digest(p)+'  '+p.name+'\n')
    print(json.dumps(counts))


def main():
    ap=argparse.ArgumentParser(description=__doc__)
    ap.add_argument('paths',nargs='+',type=Path)
    ap.add_argument('--out',required=True,type=Path)
    ap.add_argument('--complete',action='store_true',help='require exactly one complete full campaign')
    ap.add_argument('--allow-smoke',action='store_true',help='accept only smoke cases, including unguarded checks')
    ap.add_argument('--cpu-map',type=parse_cpu_map,metavar='sweep=4,ablate=12,tails=12',
                    help='explicit Linux logical CPUs for the three disjoint comparisons. '
                         'By default all phases must share one CPU')
    args=ap.parse_args()
    collect(args.out,args.paths,args.complete,args.allow_smoke,args.cpu_map)


if __name__=='__main__':
    main()
