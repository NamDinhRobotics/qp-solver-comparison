"""Reject incomplete runs. Separate status, numerical eligibility and timing."""
import argparse
from collections import Counter, defaultdict
from hashlib import sha256
from itertools import product
import json
import math
from pathlib import Path
from random import Random
from statistics import median

import numpy as np
from .adapters import SOLVERS, SWIFT_REF

HORIZONS = (10,20,30,40,0)
CONFIG = dict(schema=1, smoke=False, warmup=3, repetitions=15, seeds=list(range(5)),
              horizons=list(HORIZONS), solvers=list(SOLVERS),
              limits=dict(feas=1e-7, cost=1e-6, reference=1e-8))
ERRORS = ('rel_ineq','rel_eq','rel_objective_error','first_force_inf_N','primal_inf_error')


def require(condition, label):
    if not condition:
        raise ValueError('structured_solvers: ' + label)


def finite(x):
    return type(x) in (float,int) and math.isfinite(x)


def load(path, index, numerical=False):
    path = Path(path)
    data = json.loads((path/'records.json').read_text())
    require(data['run']==index and all(data[k]==v for k,v in CONFIG.items()), 'protocol or run index')
    require(data['build']['qpswift']==SWIFT_REF, 'unexpected qpSWIFT build')
    vfile = path/'vectors.npz'
    require(sha256(vfile.read_bytes()).hexdigest()==data['vectors_sha256'], 'vector archive digest')
    with np.load(vfile, allow_pickle=False) as archive:
        vectors = {k:archive[k] for k in archive.files}
    for key,x in vectors.items():
        require(x.ndim==1 and x.dtype==np.dtype('<f8') and np.isfinite(x).all() and
                sha256(x.tobytes()).hexdigest()==key, 'vector shape or digest')
    rng = Random(20018 + index)
    # The runner enumerates seed first.
    order = [(n,s) for s in range(5) for n in HORIZONS]
    rng.shuffle(order)
    require([(c['horizon'],c['seed']) for c in data['cases']]==order, 'case order or roster')
    for case in data['cases']:
        n, seed = case['horizon'], case['seed']
        expected = []
        for repeat in range(-3,15):
            names = list(SOLVERS)
            rng.shuffle(names)
            expected.extend((name,repeat) for name in names)
        rows = case['attempts']
        require([(a['solver'],a['repeat']) for a in rows]==expected, 'missing or misordered attempts')
        cert = case['reference']
        ref = vectors[cert['vector']]
        require(len(ref)==(25*n if n else 30), 'primal dimension')
        require(set(cert['kkt'])=={'eq','ineq','dual','stationarity','complementarity'} and
                all(finite(v) and 0<=v<=1e-8 for v in cert['kkt'].values()), 'reference KKT')
        if numerical:
            import problems
            from .validate import check, digest, reference
            p = problems.srbd_mpc(n, seed=seed) if n else problems.wbc_id(seed=seed)
            require(digest(p)==case['data_sha256'], 'matrix digest, use original numerical platform')
            rebuilt, cert2 = reference(p)
            require(np.allclose(ref, rebuilt, rtol=1e-10, atol=1e-9) and
                    math.isclose(cert2['objective'],cert['objective'],rel_tol=1e-11), 'rebuilt reference')
        for r in rows:
            expected_status = 'Status.PIQP_SOLVED' if r['solver']=='piqp' else '0'
            require(r['ok']==(r['status']==expected_status), 'invalid solver status')
            require(r['eligible']==(r['ok'] and r['passed']), 'eligibility')
            if 'error' in r:
                require(not r['passed'] and not r['eligible'], 'incomplete result')
                continue
            t = [r[k+'_ms'] for k in ('setup','solve','read','cold')]
            require(all(finite(v) and v>=0 for v in t) and min(t[1],t[3])>0 and
                    math.isclose(sum(t[:3]),t[3],abs_tol=1e-10), 'timer fields')
            require(all(finite(r[k]) and r[k]>=0 for k in ERRORS), 'invalid numerical metrics')
            score = abs(r['objective']-cert['objective'])/max(1.,abs(cert['objective']))
            require(math.isclose(score,r['rel_objective_error'],abs_tol=1e-13) and
                    r['passed']==(max(r['rel_ineq'],r['rel_eq'])<=1e-7 and score<=1e-6), 'quality rule')
            x = vectors[r['vector']]
            require(len(x)==len(ref) and math.isclose(max(abs(x-ref)),r['primal_inf_error'],abs_tol=1e-12),
                    'primal distance')
            if numerical:
                for key,val in check(p,x,ref,n).items():
                    require(math.isclose(r[key],val,rel_tol=1e-8,abs_tol=1e-11), 'score disagreement: '+key)
    return data


def summarize(paths, numerical=False):
    require(len(paths)==3, 'provide runs 0, 1 and 2')
    runs = [load(path,i,numerical) for i,path in enumerate(paths)]
    for run in runs[1:]:
        for key in ('host','packages','source_sha256','build'):
            require(run[key]==runs[0][key], 'provenance mismatch: '+key)
    digests = {}
    groups = defaultdict(list)
    blocks = {}
    for i,run in enumerate(runs):
        for case in run['cases']:
            n,s = case['horizon'],case['seed']
            key = (n,s)
            require(digests.setdefault(key,case['data_sha256'])==case['data_sha256'], 'changed QP')
            for solver in SOLVERS:
                attempts = [r for r in case['attempts'] if r['solver']==solver]
                groups[n,solver].extend(attempts)
                if all(a['eligible'] for a in attempts):
                    blocks[n,solver,i,s] = {
                        k:median(a[k] for a in attempts if a['repeat']>=0)
                        for k in ('cold_ms','solve_ms')}
    tables = {}
    for (n,solver), attempts in sorted(groups.items()):
        measured = [a for a in attempts if a['repeat']>=0]
        good = [a for a in measured if a['eligible']]
        summary = dict(n_attempted=len(measured), n_ok=sum(a['ok'] for a in measured),
            n_eligible=len(good), n_warmup_failed=sum(not a['eligible'] for a in attempts if a['repeat']<0),
            status=Counter(a['status'] for a in measured),
            exceptions=Counter(a['error'] for a in measured if 'error' in a),
            max_errors_among_successful_status={k:max((a[k] for a in measured if a['ok'] and k in a),
                                                      default=None) for k in ERRORS})
        cases = [(i,s) for i,s in product(range(3),range(5)) if (n,solver,i,s) in blocks]
        summary['complete_blocks'] = len(cases)
        for metric in ('cold_ms','solve_ms'):
            observations = [blocks[n,solver,i,s][metric] for i,s in cases]
            ratios = [blocks[n,'piqp',i,s][metric]/blocks[n,solver,i,s][metric] for i,s in cases
                      if (n,'piqp',i,s) in blocks]
            summary[metric] = dict(median_block_median=median(observations) if len(observations)==15 else None,
                piqp_over_solver=median(ratios) if len(ratios)==15 else None, matched_blocks=len(ratios))
        tables.setdefault('N'+str(n) if n else 'WBC',{})[solver] = summary
    return dict(scope='All 15 run-seed blocks required for medians. Warmups count for eligibility only.',
                numerical_recheck=numerical, tables=tables)


if __name__=='__main__':
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument('paths', nargs=3, type=Path)
    ap.add_argument('--numerical', action='store_true', help='regenerate all matrices and rescore all vectors')
    args = ap.parse_args()
    print(json.dumps(summarize(args.paths, args.numerical), indent=2, allow_nan=False))
