"""Reconstruct common-interface attempts from raw vectors, timings and KKT witnesses."""
import argparse
from revision.runtime_checks import blas_inventory
from collections import Counter, defaultdict
from datetime import datetime
import gzip
import hashlib
import json
from pathlib import Path
import re
import statistics as st

import numpy as np

from revision import check_guard
from revision.provenance import read, trial, sha
from revision.replay import write, record_checksums
from . import bridge
from .design import (PATHS, HORIZONS, CHECK_HORIZONS, FORMS, DENSE_PLUGINS, SPARSE_PLUGINS,
                     KEYS, EXPECTED_SOLVERS, REPEATS, WARMUP, ORDER_SEED, MIN_REST_NS,
                     problem, schedule, sources, need, fingerprint, dense)
from .quality import reference, assess

SCREENS = ('valid','quality','first','restored')
ORIGINAL = tuple(sorted(EXPECTED_SOLVERS))
ALL = ORIGINAL+DENSE_PLUGINS+SPARSE_PLUGINS
POOLS = dict(wrappers=ORIGINAL, plus_pair=ORIGINAL+DENSE_PLUGINS[:2],
             original14=ORIGINAL+DENSE_PLUGINS, without_pair=ORIGINAL+DENSE_PLUGINS[2:]+SPARSE_PLUGINS,
             all16=ALL)


def check_result(row):
    """Match reported success to the retained native status, when exposed by qpsolvers 4.13.0."""
    solver,form = row['solver'], row['form']
    status, error, found = row['status'], row['error'], row['found']
    rejection = 'ProblemError: problem has sparse matrices'
    unsupported = solver=='quadprog' and form=='sparse'
    need(unsupported==row['unsupported']==(error==rejection),'unsupported path')
    if error is not None:
        need(not found and not status,'conflicting success/status and error')
        return
    if solver in SPARSE_PLUGINS+DENSE_PLUGINS:
        need(found==(status==bridge.SUCCESS.get(solver,'0')), 'native status')
    elif solver in ('daqp','highs','quadprog'):
        need(status is None,'unexpected packaged status')
    else:
        need(isinstance(status,str) and status,'missing packaged status for '+solver)
        codes = dict(clarabel='Solved', ecos='0', osqp='solved', piqp='PIQP_SOLVED',
                     proxqp='PROXQP_SOLVED', qpalm='solved', scs='solved')
        if solver in ('clarabel','piqp','proxqp'):
            status=status.rsplit('.',1)[-1]
        # OSQP/SCS expose the text label for status_val=1. Reject inaccurate variants.
        success = status == ('optimal' if solver=='cvxopt' else codes[solver])
        need(found==success,'packaged status disagreement '+solver+' '+status)


def audit_design(folder, meta, functional):
    run = meta['run']
    need(meta['schema']==1 and run==meta['seed'] and run in range(3), 'seed')
    need(meta['timed']==(not functional) and meta['check_only']==functional, 'profile')
    need(tuple(meta['horizons'])==(CHECK_HORIZONS if functional else HORIZONS), 'grid')
    need(meta['warmup']==(0 if functional else WARMUP) and
         meta['repeats']==(1 if functional else REPEATS), 'repetition count')
    need([list(x) for x in PATHS]==meta['paths'] and len(set(PATHS))==27 and
         len(set(ALL))==16 and meta['order_seed']==ORDER_SEED+run, 'solver grid')
    need(meta['source']==sources(), 'collector hash')
    b = meta['bridge']
    need(b['sources']==bridge.sources() and b['versions']==bridge.pins()
         and b['settings']==bridge.SETTINGS, 'extension build')
    need(b['abi']==1 and b['library']=='libroster.so' and len(b['options'])==10 and
         b['archive_mode'] in ('pinned-shared-link','private-pic-rebuild'), 'extension ABI')
    need(meta['structured']['qpswift']=='24608b671d0e7ecde4d14ee8530d1656d6940fd1',
         'sparse adapter version')
    need('qpsolvers.solve_problem' in meta['wrapper_sources'] and
         len(meta['wrapper_sources'])>=14, 'Python adapter coverage')
    for h in [b['binary'],b['manifest_sha256'],meta['structured']['hpipm_wrapper'],
              *meta['wrapper_sources'].values(),*meta['structured']['sha256'].values()]:
        need(re.fullmatch(r'[a-f0-9]{64}',h), 'invalid binary or source digest')
    env = meta['environment']
    need(env['versions']['qpsolvers']=='4.13.0', 'dispatch version')
    if functional:
        need(all(meta[k] is None for k in ('started_unix_ns','ended_unix_ns','min_rest_ns')),
             'timed smoke recording')
    else:
        guard = read(folder.parent/'decision.json')
        need(meta['min_rest_ns']==MIN_REST_NS and guard['paced']=='1' and
             not guard['gpu_monitor'] and env['affinity']==[guard['cpu']], 'pacing or affinity')
        need(guard['kernel']==env['kernel'] and guard['python']==env['python'] and
             env['platform']=='Linux' and meta['blas'] and
             all(r['threads']==1 for r in meta['blas']), 'different host or BLAS')
        need(all(guard['source'][k]==v for k,v in sources().items() if k.startswith('revision/')),
             'collector changed')
        need(datetime.fromisoformat(guard['launch']).timestamp() <= meta['started_unix_ns']*1.e-9 <
             meta['ended_unix_ns']*1.e-9 <= datetime.fromisoformat(guard['ended']).timestamp(),
             'outside guard')


def check_problem(data,N,meta,portable):
    cases = {}
    for form in FORMS:
        expected = problem(N,meta['seed'],form)
        p = {}
        for key in KEYS:
            if expected[key] is None:
                continue
            a = data[f'{N}_{form}_{key}']
            b = dense(expected[key])
            need(a.shape==b.shape and a.dtype==np.dtype('<f8') and np.isfinite(a).all(),
                 'bad matrix shape or values')
            match = np.allclose(a,b,rtol=1.e-12,atol=1.e-12) if portable else np.array_equal(a,b)
            need(match, f'input reconstruction {N} {form} {key}')
            p[key] = a
        need(fingerprint(p)==meta['inputs'][str(N)][form], 'input digest')
        cases[form] = p
    return tuple(cases[k] for k in FORMS)


def read_block(root, functional, portable):
    folder = root if functional else trial(root)
    proof = read(folder/'receipt.json')
    need(set(proof)=={'design.json','arrays.npz','vectors.npz','calls.json'} and
         all(sha(folder/k)==v for k,v in proof.items()),'recording receipt')
    meta = read(folder/'design.json')
    audit_design(folder,meta,functional)
    seed = meta['seed']
    with np.load(folder/'vectors.npz',allow_pickle=False) as f:
        vectors = {k:f[k] for k in f.files}
        need(len(vectors)==len(f.files), 'duplicate vector')
    need(all(x.dtype==np.dtype('<f8') and hashlib.sha256(x.tobytes()).hexdigest()==k
             for k,x in vectors.items()), 'answer hashes')
    calls = read(folder/'calls.json')
    need(len(calls)==len(schedule(seed,functional)), 'incomplete schedule')
    keys = {f'{n}_{form}_{k}' for n in meta['horizons'] for form in FORMS
            for k in (KEYS if form=='sparse' else KEYS[:4])}
    need(set(meta['inputs'])=={str(n) for n in meta['horizons']}, 'input coverage')
    prev = None
    for i,(tag,row) in enumerate(zip(schedule(seed,functional),calls,strict=True)):
        need((row['N'],row['repeat'],row['form'],row['solver'])==tag and
             row['id']==i and row['seed']==seed, 'path identity')
        if functional:
            need(all(row[t] is None for t in ('ns','start_ns','end_ns','rest_ns')), 'timed functional')
        else:
            ns = row['ns']
            need(isinstance(ns,int) and ns>0 and row['end_ns']-row['start_ns']==ns and
                 row['rest_ns']==max(MIN_REST_NS,ns),'duration')
            if prev is not None:
                need(row['start_ns']-prev['end_ns']>=prev['rest_ns'],'missing pacing interval')
            prev = row
    if not functional:
        need(calls[-1]['end_ns']-calls[0]['start_ns']+calls[-1]['rest_ns'] <=
             meta['ended_unix_ns']-meta['started_unix_ns'], 'timeline too long')
    need(set(vectors)=={r['vector'] for r in calls if r['vector'] is not None}, 'unreferenced answers')
    references = {}
    with np.load(folder/'arrays.npz',allow_pickle=False) as data:
        need(len(data.files)==len(keys) and set(data.files)==keys,'matrix coverage')
        for n in meta['horizons']:
            c,s = check_problem(data,n,meta,portable)
            ref = reference(c,s)
            references[n] = ref
            cache = {}
            for row in (r for r in calls if r['N']==n):
                form,solver = row['form'],row['solver']
                x = vectors.get(row['vector'])
                finite = x is not None and x.shape==(c if form=='condensed' else s)['q'].shape \
                         and bool(np.isfinite(x).all())
                need(finite==row['finite'] and isinstance(row['found'],bool), 'output validation')
                check_result(row)
                row.update(valid=bool(finite and row['found'] and not row['error']),
                           quality=False,first=False,restored=False)
                if row['valid']:
                    k = (row['vector'],form)
                    if k not in cache:
                        cache[k] = assess(c,s,ref,x,form)
                    row.update(cache[k])
    return meta,calls,references,sha(folder/'receipt.json')


def counts(rows):
    return dict(attempts=len(rows),
                found=sum(r['found'] for r in rows), finite=sum(r['finite'] for r in rows),
                exceptions=sum(bool(r['error']) for r in rows),
                unsupported=sum(r['unsupported'] for r in rows),
                private_copy_modified=sum(not r['input_unchanged'] for r in rows),
                **{screen:sum(r[screen] for r in rows) for screen in SCREENS})


def cells(rows, functional):
    groups = defaultdict(list)
    for row in rows:
        groups[row['N'],row['seed'],row['form'],row['solver']].append(row)
    out = {}
    for key,block in sorted(groups.items()):
        n,seed,form,name = key
        scored = [r for r in block if r['repeat']>=0]
        warm = [r for r in block if r['repeat']<0]
        need(len(scored)==(1 if functional else REPEATS) and
             len(warm)==(0 if functional else WARMUP), 'cell sizes')
        out[key] = dict(N=n,seed=seed,form=form,solver=name,
                        warmup=counts(warm), measured=counts(scored),
                        passes={s:all(r[s] for r in block) for s in SCREENS},
                        median_ms=None if functional else st.median(r['ns'] for r in scored)*1.e-6,
                        failures=dict(Counter(r['error'] or r['status'] or 'missing' for r in block
                                              if not r['valid'])),
                        worst={k:max((r[k] for r in scored if r['valid']),default=None)
                               for k in ('V','D','D_full','force_N','first_N')})
    return out


def compare(records,pool,screen,fixed=False):
    eligible = {f:sorted({s for form,s in PATHS if form==f and s in pool}) for f in FORMS}
    if fixed:
        eligible = {form:[s for s in cand if all(records[n,j,form,s]['passes'][screen]
                          for n in HORIZONS for j in range(3))] for form,cand in eligible.items()}
    rows = []
    winners = {form:Counter() for form in FORMS}
    for n in HORIZONS:
        pairs = []
        for j in range(3):
            choices = {}
            for form,names in eligible.items():
                acceptable = [records[n,j,form,s] for s in names if records[n,j,form,s]['passes'][screen]]
                if not acceptable:
                    continue
                best = min(acceptable,key=lambda r:(r['median_ms'],r['solver']))
                choices[form] = dict(solver=best['solver'],ms=best['median_ms'])
            if len(choices)==2:
                for form in FORMS:
                    winners[form][choices[form]['solver']] += 1
                pairs.append(dict(seed=j,**choices,
                                  ratio=choices['sparse']['ms']/choices['condensed']['ms']))
        values = [p['ratio'] for p in pairs]
        # Require all seeds before printing a crossing or a value at one horizon.
        rows.append(dict(N=n,paired=len(values),pairs=pairs,
                         median=st.median(values) if len(values)==3 else None,
                         span=[min(values),max(values)] if len(values)==3 else None))
    crossings = []
    for a,b in zip(rows,rows[1:]):
        if a['median'] is not None and b['median'] is not None and (a['median']-1)*(b['median']-1)<0:
            crossings.append([a['N'],b['N']])
    return dict(solvers=eligible,winner_counts=winners,curve=rows,crossings=crossings,
                straddles=[r['N'] for r in rows if r['span'] and r['span'][0]<1<r['span'][1]],
                tied=[r['N'] for r in rows if r['median']==1.],
                incomplete=[r['N'] for r in rows if r['paired']<3])


def summary(attempts,records,complete):
    paths = {}
    use = [r for r in attempts if r['repeat']>=0]
    for form,name in PATHS:
        subset = [r for r in use if r['form']==form and r['solver']==name]
        rr = [v for v in records.values() if v['form']==form and v['solver']==name]
        paths[form+'/'+name] = dict(**counts(subset),cells=len(rr),
                    complete={s:sum(v['passes'][s] for v in rr) for s in SCREENS})
    report = dict(measured=counts(use),warmup=counts([r for r in attempts if r['repeat']<0]),
                  paths=paths,errors=dict(Counter(row['error'] for row in attempts if row['error'])),
                  curves={})
    if complete:
        need(len(records)==19*3*27 and len(use)==7695 and len(attempts)==10773, 'completeness')
        for s in SCREENS:
            scenarios = {k:compare(records,pool,s) for k,pool in POOLS.items()}
            scenarios['fixed16'] = compare(records,ALL,s,True)
            for name in ORIGINAL:
                scenarios['within_'+name] = compare(records,[name],s)
            report['curves'][s] = scenarios
    return report


def audit(roots,out,partial=False,functional=False,portable=False):
    need(__debug__, 'enable assertions')
    need(1<=len(roots)<=3 and (len(roots)==3 or partial or functional), 'number of inputs')
    guard = None if functional else check_guard.campaign(roots)
    if guard:
        need(len({r['cpu'] for r in guard['runs']})==1, 'mixed core types')
    inputs, attempts, witnesses = {}, [], {}
    comparison = None
    for root in roots:
        meta, rows, refs, receipt = read_block(root,functional,portable)
        seed = meta['seed']
        need(seed not in inputs, 'duplicate seed')
        current = {k:meta[k] for k in ('blas','source','wrapper_sources','environment','structured','bridge')}
        current['blas'] = blas_inventory(current['blas'])
        if comparison is None:
            comparison = current
        need(comparison==current,'changed wrappers, inputs, affinity or binaries')
        inputs[seed] = dict(inputs=meta['inputs'],receipt=receipt)
        attempts.extend(rows)
        witnesses[seed] = refs
    complete = set(inputs)=={0,1,2} and not functional and not partial
    records = cells(attempts,functional)
    data = summary(attempts,records,complete)
    data.update(schema=1, complete=complete, timed=not functional, guards=guard, portable=portable,
                identity=comparison, inputs=inputs,
                max_kkt=max(max(rr[k].values()) for cases in witnesses.values() for rr in cases.values()
                            for k in ('sparse_residuals','condensed_residuals')))
    out.mkdir()
    write(out/'summary.json',data)
    write(out/'cells.json',list(records.values()))
    for name,blob in [('references',witnesses),('attempts',attempts)]:
        with (out/(name+'.json.gz')).open('xb') as file, gzip.GzipFile(fileobj=file,mode='wb',mtime=0) as f:
            f.write(json.dumps(blob,sort_keys=True,separators=(',',':'),allow_nan=False).encode())
    record_checksums(out)
    return data


if __name__=='__main__':
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('roots',type=Path,nargs='+',help='guard roots, or raw folders for --functional')
    p.add_argument('--out',type=Path,required=True)
    p.add_argument('--partial',action='store_true')
    p.add_argument('--functional',action='store_true')
    p.add_argument('--portable',action='store_true')
    a = p.parse_args()
    d = audit(a.roots,a.out,a.partial,a.functional,a.portable)
    print(d['measured'], 'reference residual',d['max_kkt'])
    if d['complete']:
        for k in (*POOLS,'fixed16'):
            r = d['curves']['quality'][k]
            print(k,r['crossings'],r['winner_counts'],r['incomplete'])
