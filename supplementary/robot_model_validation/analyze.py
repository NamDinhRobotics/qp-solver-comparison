"""Verify all Go2 calls and summarize fresh solves. Arguments are run directories."""
import argparse
from collections import Counter, defaultdict
import json
import math
from pathlib import Path
import statistics
import numpy as np

from repro_config import EXPECTED_SOLVERS
from .protocol import (CASES, FEASIBILITY, FEET, FIELDS, GAP, GO2_HASH, REPEATS,
                       WARMUPS, digest, objective, reference_metrics, score)


def require(value, msg):
    if not value:
        raise ValueError(msg)


def same(x, y):
    return math.isclose(x, y, abs_tol=1e-10, rel_tol=1e-9)


def validate_cases(cases):
    require(set(cases)=={k for seq in CASES.values() for k in seq}, 'Incomplete cases')
    data = {}
    for name, item in cases.items():
        d = {k:np.asarray(item['arrays'][k]) for k in FIELDS}
        code = name.split('_')[-1] if name not in CASES['controls'] else '0123'
        nf = 3*len(code)
        n = 18+nf
        m = item['meta']
        require(m['feet']==[FEET[int(i)] for i in code], f'{name}: wrong support')
        require([d[k].shape for k in FIELDS]==[(n,n),(n,),(2*nf+24,n),(2*nf+24,),
                (6+nf,n),(6+nf,)], f'{name}: wrong dimensions')
        require(all(np.isfinite(d[k]).all() for k in FIELDS), f'{name}: non-finite input')
        require(np.allclose(d['P'],d['P'].T) and np.linalg.eigvalsh(d['P']).min()>0,
                f'{name}: non-positive-definite Hessian')
        require(np.linalg.matrix_rank(d['A'])==6+nf, f'{name}: rank deficient')
        if name!='synthetic':
            pts = np.asarray(m['all_feet_xyz_m'])
            require(m['model']=='go2' and m['joint_limit_policy']==
                    ('fixed' if name.startswith('fixed_') else 'URDF'), 'Wrong model')
            require(pts.shape==(4,3) and len(np.unique(pts.round(9),axis=0))==4,
                    f'{name}: ambiguous contact frames')
            require(all(abs(z)<=1e-8 if str(i) in code else z>=1e-3
                        for i,z in enumerate(pts[:,2])), f'{name}: invalid foot height')
            require(np.linalg.matrix_rank(d['A'][6:,:18])==nf, f'{name}: invalid contact rank')
        ref = item['reference']
        x,y,z = [np.asarray(ref[k]) for k in ('x','y','z')]
        err = reference_metrics(d,x,y,z)
        require(all(0<=v<=1e-8 and same(ref['kkt'][k],v) for k,v in err.items()),
                f'{name}: reference KKT failure')
        require(same(objective(d,x),ref['objective']) and
                same(float(x[20::3].sum()),ref['total_normal_N']), 'Wrong reference summary')
        require(np.flatnonzero(abs(d['G']@x-d['h'])<=1e-7).tolist()==ref['active'],
                f'{name}: wrong active set')
        data[name] = d
    return data


def read(root, cases, data):
    m = json.loads((root/'manifest.json').read_text())
    require(m['complete'] and m['schema']==1 and m['experiment']=='go2_support' and
            m['step_order']==CASES and tuple(m['solvers'])==EXPECTED_SOLVERS and
            m['urdf_sha256']==GO2_HASH and m['feasibility_limit']==FEASIBILITY and
            m['cost_limit']==GAP, 'Wrong protocol')
    require((m['warmups'],m['repeats'])==((1,1) if m['smoke'] else (WARMUPS,REPEATS)),
            'Wrong sample counts')
    for name in ('attempts.jsonl','cases.json'):
        require(digest(root/name)==m['files'][name], f'Checksum failure for {name}')
    require(json.loads((root/'cases.json').read_text())==cases, 'Case set changed across runs')
    expected={(i,solver,series,step) for i in range(-m['warmups'],m['repeats'])
              for solver in EXPECTED_SOLVERS for series,seq in CASES.items()
              for step in range(len(seq))}
    require(len(expected)==m['row_count'], 'Incomplete row count')
    rows = []
    with (root/'attempts.jsonl').open() as f:
        for order,line in enumerate(f):
            r = json.loads(line)
            i,solver,s,k = key = tuple(r[key] for key in ('index','solver','series','step'))
            require(key in expected and order==r['order'], 'Duplicate or unexpected row')
            expected.remove(key)
            require(r['phase']==('warmup' if i<0 else 'measurement'), 'Wrong phase')
            name = CASES[s][k]
            require(name==r['case'] and r['previous']==(CASES[s][k-1] if k else None),
                    'Wrong case order')
            if k:
                prev=rows[-1]
                require((prev['series'],prev['solver'],prev['index'],prev['step'])==
                        (s,solver,i,k-1), 'Broken transition')
            if solver in m['missing']:
                require(r['ms'] is None and r['status']=='not_available', 'Missing solver')
            else:
                require(r['ms'] is not None and math.isfinite(r['ms']) and r['ms']>0,
                        'Invalid duration')
            if r['status']=='ok':
                require(r['solver_found'] is True, 'Contradictory solver status')
                values = score(data[name],np.asarray(r['x']),cases[name]['reference'])
                require(all(same(v,r[field]) for field,v in values.items()),
                        f'Incorrect score for {key}')
            else:
                require(not r['quality_pass'], 'Failed solution accepted')
            r['run'] = m['run']
            rows.append(r)
    require(not expected, 'Missing rows')
    return m, rows


def stats(rows):
    timed = [r for r in rows if r['index']>=0]
    warm_failed = sum(r['index']<0 and r['status']!='ok' for r in rows)
    ok = [r for r in timed if r['status']=='ok']
    complete = len(ok)==len(timed) and not warm_failed
    n_pass = sum(r['quality_pass'] for r in ok)
    by_run = defaultdict(list)
    for r in ok:
        by_run[r['run']].append(r['ms'])
    medians = {str(k):statistics.median(v) for k,v in sorted(by_run.items())} if complete else {}
    maxima = {k:max((r[k] for r in ok), default=None)
              for k in ('force_linf_N','contact_bound_excess_N','torque_excess_Nm',
                        'relative_gap','normalized_equality','normalized_inequality')}
    return dict(n_expected=len(timed), n_ok=len(ok), n_quality_pass=n_pass,
                status_counts=dict(Counter(r['status'] for r in timed)), warmup_failed=warm_failed,
                over_1ms=sum(r['ms']>1. for r in ok), maxima=maxima, run_medians_ms=medians,
                median_ms=statistics.median(medians.values()) if medians else None,
                eligible=complete and n_pass==len(timed))


def group(rows):
    results = {s:stats([r for r in rows if r['solver']==s]) for s in EXPECTED_SOLVERS}
    order = sorted((s for s in results if results[s]['median_ms'] is not None),
                   key=lambda s:results[s]['median_ms'])
    return dict(order_complete=order, order_screened=[s for s in order if results[s]['eligible']],
                solvers=results)


def summarize(roots):
    cases = json.loads((roots[0]/'cases.json').read_text())
    data = validate_cases(cases)
    runs = {}
    rows = []
    for root in roots:
        m, r = read(root,cases,data)
        require(m['run'] not in runs, 'Duplicate run')
        runs[m['run']] = m
        rows.extend(r)
    require(len({m['smoke'] for m in runs.values()})==1, 'Mixed run profiles')
    require(all(m['env']==runs[next(iter(runs))]['env'] for m in runs.values()), 'Different environments')
    smoke = m['smoke']
    if not smoke:
        require(set(runs)=={0,1,2}, 'Require sessions 0, 1 and 2')
    switches=[r for r in rows if r['series']!='controls' and r['step']>0]
    timed = [r for r in rows if r['index']>=0]
    refs = {k:dict(contacts=len(v['meta']['feet']), active=len(v['reference']['active']),
                   max_kkt=max(v['reference']['kkt'].values()), normal_N=v['reference']['total_normal_N'])
            for k,v in cases.items()}
    return dict(runs=sorted(runs), smoke=smoke, n_unique=len(data),
                measured_slots=len(timed), n_ok=sum(r['status']=='ok' for r in timed),
                n_quality_pass=sum(r['quality_pass'] for r in timed),
                switch_slots=sum(r['index']>=0 for r in switches),
                reference=refs,
                per_case={k:group([r for r in rows if r['case']==k]) for k in sorted(cases)},
                after_switch=group(switches),
                by_support_after_switch={str(n):group([r for r in switches
                    if refs[r['case']]['contacts']==n]) for n in (2,3,4)},
                by_pose_after_switch={p:group([r for r in switches if r['series']==p])
                                      for p in CASES if p!='controls'})


if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('runs',nargs='+',type=Path)
    print(json.dumps(summarize(parser.parse_args().runs),allow_nan=False,indent=2))
