"""Offline validation of a prospective run. Never reads the archived JSON as a fallback."""
from pathlib import Path
import argparse
import lzma
import hashlib
import json
import math

import numpy as np
import problems
import repro_measurement as rm
from repro_config import EXPECTED_SOLVERS, NATIVE_CONFIGURATIONS
from reference_qp import solve

# Descriptive sensitivity analysis, not robot safety limits.
RESIDUAL_LIMIT = 1e-7
COST_LIMIT = 1e-6
ARTIFACTS = {'python': 'results.json', 'native': 'cpp_results.json',
             'proxqp_recheck': 'proxqp_recheck.json', 'matched': 'matched_tolerance.json',
             'seed': 'seed_study.json', 'warmstart': 'warmstart_controlled.json',
             'urdf': 'wbc_urdf.json', 'gpu': 'gpu_floor.json'}


def require(condition, msg):
    if not condition:
        raise ValueError(msg)


def load_verified(root):
    def read(name):
        p = root / name
        if not p.exists():
            return lzma.decompress((root / (name + '.xz')).read_bytes())
        return p.read_bytes()
    manifest = json.loads(read('run_manifest.json'))
    require(manifest['kind'] == 'prospective_measurement' and manifest['profile'] == 'full'
            and manifest['state'] == 'complete', 'Require a completed full run')
    data = {}
    for stage, name in ARTIFACTS.items():
        entry = manifest['stages'][stage]
        if stage in ('gpu', 'urdf') and entry['state'] == 'skipped':
            continue
        require(entry['state'] == 'ok', 'Invalid stage ' + stage)
        raw = read(name)
        require(hashlib.sha256(raw).hexdigest() == entry['sha256'], 'Invalid SHA256 for ' + name)
        data[stage] = json.loads(raw)
    return data, manifest


def verify_row(row, n, native=False):
    attempts = row['attempts']
    ok = (lambda a: a['ok']) if native else (lambda a: a['status'] == 'ok')
    successes = [a for a in attempts if ok(a)]
    require(row['n_expected'] == n and len(attempts) == row['n_attempted'] <= n and
            len(successes) == row['n_ok'] and row['n_failed'] == len(attempts)-len(successes),
            'Inconsistent sample counts')
    for a in successes:
        require(math.isfinite(a['ms']) and a['ms'] >= 0 and math.isfinite(a['objective']),
                'Invalid measurement')
    result = {k: row[k] for k in ['n_expected','n_attempted','n_ok','n_failed','status']}
    complete = len(successes) == n and row['warmup_failed'] == 0
    require((row['status'] == 'ok') == complete, 'Status contradicts observed attempts')
    if complete:
        stats = rm.latency([a['ms'] for a in successes])
        for key in ('median_ms','p95_ms','p99_ms'):
            require(math.isclose(stats[key], row[key], rel_tol=1e-8, abs_tol=1e-10),
                    f'Incorrect {key}')
            result[key] = stats[key]
        result['max_ms'] = stats['max_ms']
        for budget in (1, 10, 30):
            result[f'over_{budget}ms'] = sum(a['ms'] > budget for a in successes)
    return result


def value(model, x):
    return float(.5 * x @ (model['P'] @ x) + model['q'] @ x)


def model_reference(n):
    dense = problems.srbd_mpc(horizon=n, form='condensed', seed=0) if n else problems.wbc_id(seed=0)
    ref = solve(dense, dense['q'], with_primal=True)
    if n:
        sparse = problems.srbd_mpc(horizon=n, form='sparse', seed=0)
        # Reconstruct the unique state stack from the equality system.
        from scipy.sparse.linalg import spsolve_triangular
        cut = 13*n
        A, b = sparse['A'], sparse['b']
        u = np.asarray(ref['x'])
        x0 = spsolve_triangular(A[:, :cut], b, lower=True)
        x = spsolve_triangular(A[:, :cut], b - A[:, cut:] @ u, lower=True)
        offset = value(sparse, np.r_[x0, np.zeros_like(u)])
        difference = value(sparse, np.r_[x,u]) - ref['optimum'] - offset
        require(abs(difference) <= 1e-8, 'Formulation equivalence check failed')
        ref.update(sparse_cost_offset=offset, mapping_error=difference)
    else:
        sparse = None
    return dense, sparse, ref


def validate_solutions(row, target, model, ref, n):
    """Reconstruct the condensed cost on controls for both formulations."""
    if row['status'] != 'ok':
        return {}
    expected = np.asarray(ref['x'])
    worst_cost = worst_primal = worst_first = 0.
    for a in row['attempts']:
        x = np.asarray(a['x'])
        m = rm.metrics(*(model[k] for k in ['P','q','G','h','A','b']), x)
        for k,v in m.items():
            if v is not None:
                require(math.isclose(a[k], v, abs_tol=1e-8, rel_tol=1e-10), 'Score mismatch ' + k)
        u = x[-len(expected):]
        err = abs(value(target,u)-ref['optimum'])/max(1.,abs(ref['optimum']))
        worst_cost = max(worst_cost, err)
        worst_primal = max(worst_primal, rm.primal_violation(m))
        worst_first = max(worst_first, float(np.max(np.abs(u[:12]-expected[:12]))))
    result = dict(max_cost_distance=worst_cost, max_primal=worst_primal,
                  passes=worst_cost <= COST_LIMIT and worst_primal <= RESIDUAL_LIMIT)
    if n:
        result['first_control_error_N'] = worst_first
    return result


def fastest(rows, keys):
    if not keys:
        return None
    winner = min(keys, key=lambda s: (rows[s]['median_ms'], s))
    return dict(solver=winner, ms=rows[winner]['median_ms'], roster=sorted(keys))


def ratios(rows, ns):
    """Keep asymmetric support distinct from paired and fixed-panel comparisons."""
    panels, answer = {}, {}
    for n in ns:
        panels[n] = {}
        for form in ['sparse','condensed']:
            subset = rows[f'srbd_mpc_{form}_N{n}']
            panels[n][form] = {s for s,r in subset.items() if r['status']=='ok'}
            panels[n][form+'_screen'] = {s for s,r in subset.items() if r.get('passes')}
    for n, panel in panels.items():
        a, b = (rows[f'srbd_mpc_{form}_N{n}'] for form in ['sparse','condensed'])
        comparisons = {}
        for suffix in ('','_screen'):
            left, right = panel['sparse'+suffix], panel['condensed'+suffix]
            common = left & right
            fixed = set.intersection(*(p['sparse'+suffix] & p['condensed'+suffix]
                                       for p in panels.values()))
            for name, x, y in [('available',left,right),('common',common,common),('fixed',fixed,fixed)]:
                l, r = fastest(a,x), fastest(b,y)
                comparisons[name+suffix] = {'sparse':l, 'condensed':r,
                    'ratio':r['ms']/l['ms'] if l and r else None}
            comparisons['within'+suffix] = {s:b[s]['median_ms']/a[s]['median_ms'] for s in sorted(common)}
        answer[str(n)] = comparisons
    return answer


def evaluate(data, manifest):
    from reviewer_warm import summarize
    ns = [10,20,30,40]
    py = data['python']
    main, refs, native = {}, {}, {}
    models = {}
    for n in ns+[None]:
        dense, sparse, ref = models[n] = model_reference(n)
        refs[dense['meta']['name']] = ref
        for model in ([sparse,dense] if n else [dense]):
            name = model['meta']['name']
            rows = py['instances'][name]['rows']
            require(set(rows)==set(EXPECTED_SOLVERS), 'Wrong solver roster')
            main[name] = {}
            for s,row in rows.items():
                out = verify_row(row, 100 if n else 400)
                out.update(validate_solutions(row,dense,model,ref,n))
                main[name][s] = out
        q = dense['q']
        g = q * (1 + 1e-3*np.sin(.1*102 + np.arange(len(q))))
        ref['last_hot'] = solve(dense,g)
    require(set(main)==set(py['instances']), 'Unexpected instances')
    for row in data['native']:
        name, s = row['instance'], row['solver']
        r = verify_row(row, 100, True)
        ref = refs[name]
        if s.endswith('_hotstart'):
            ref = ref['last_hot']
            reset = row['paired_reset']
            r['fresh'] = verify_row(reset,100,True)
            diffs, linf = [], []
            for i,(hot, fresh) in enumerate(zip(row['attempts'],reset['attempts'])):
                require(hot['linear_term_index']==fresh['linear_term_index']==i+3, 'Mismatched gradient')
                if hot['ok'] and fresh['ok']:
                    diffs.append(abs(hot['objective']-fresh['objective'])/max(1.,abs(fresh['objective'])))
                    linf.append(hot['primal_linf_difference'])
            quality = row['pair_quality']
            require(quality['n_paired']==len(diffs), 'Incorrect pair count')
            if diffs:
                require(math.isclose(max(diffs), quality['max_rel_objective_difference'], abs_tol=1e-10)
                        and math.isclose(max(linf),quality['max_primal_linf_difference'],abs_tol=1e-10),
                        'Pair comparison disagreement')
            r['pair_quality'] = quality
            if quality['complete']:
                r['fresh_over_hot'] = r['fresh']['median_ms']/r['median_ms']
        if r['status']=='ok':
            r['max_primal'] = max(a['rel_violation'] for a in row['attempts'])
            r['last_objective'] = row['attempts'][-1]['objective']
            r['last_distance'] = abs(r['last_objective']-ref['optimum'])/max(1.,abs(ref['optimum']))
        require(s not in native.setdefault(name,{}), 'Duplicate native record')
        native[name][s] = r
    require(set(native)==set(refs) and all(set(v)==set(NATIVE_CONFIGURATIONS) for v in native.values()),
            'Native solver roster incomplete')
    matched = {}
    for key, n in [('sparse_N40',40),('wbc',None)]:
        d, sp, ref = models[n]
        block = data['matched'][key]
        scores = matched[key] = {}
        for s,modes in block['rows'].items():
            scores[s]={}
            for mode,r in modes.items():
                out = verify_row(r,60)
                out.update(validate_solutions(r,d,sp or d,ref,n))
                val, used, _ = rm.independent_reference(block['reference_solvers'],excluded=s)
                require(s not in r['reference_solvers'] and r['reference_solvers']==used
                        and val==r['reference_leave_one_out'], 'Incorrect leave-one-out reference')
                if r['status']=='ok' and val is not None:
                    gap = max(abs(a['objective']-val)/max(1,abs(val)) for a in r['attempts'])
                    require(math.isclose(gap,r['subopt']), 'Incorrect numerical distance')
                    out['loo_distance']=gap
                out.update(has_setting=r['matched_settings_available'],
                           n_target=r['n_primal_target'], attained=r['attained_primal_target'])
                require(out['n_target']==sum(a['status']=='ok' and rm.primal_violation(a)<=block['eps']
                                            for a in r['attempts']), 'Incorrect target count')
                scores[s][mode]=out
    urdf = {}
    if 'urdf' in data:
        for case,b in dict(synthetic=data['urdf']['synthetic'],**data['urdf']['instances']).items():
            urdf[case] = dict(meta=b['meta'], rows={})
            for s,row in b['rows'].items():
                out=verify_row(row,200)
                for key in ['base_lin_acc','base_ang_acc','active_inequalities_at_1e_7','fz_over_weight',
                            'max_signed_Gx_minus_h','rel_eq_violation','rel_ineq_violation']:
                    if key in row:
                        out[key]=row[key]
                urdf[case]['rows'][s]=out
    return dict(schema=1, environment=py['env'], protocol=manifest['protocol'],
                screen=dict(max_primal=RESIDUAL_LIMIT, max_cost_distance=COST_LIMIT),
                reference=refs, main=main, ratios=ratios(main,ns), native=native,
                proxqp=data['proxqp_recheck']['rows'], threshold=py['proxqp_threshold'],
                infeasible=py['infeasible'], tiny={s:verify_row(r,200) for s,r in py['overhead'].items()},
                matched=matched, urdf=urdf, warm=summarize(data['warmstart'],data['seed']))


if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('run',type=Path)
    parser.add_argument('output',type=Path)
    args=parser.parse_args()
    rm.require_new_output(args.output)
    summary=evaluate(*load_verified(args.run))
    rm.write_json_new(args.output,summary)
    print('Wrote',args.output)
