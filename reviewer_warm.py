"""Recompute warm-start and seed summaries from the schema-4 measurement logs.

No solver calls. Run `python reviewer_warm.py /path/to/run` to print JSON.
The caller verifies file provenance. This module checks the recorded numerical
evidence and recomputes comparisons. It cannot reconstruct a complete primal
vector, a KKT system or a clock reading from the smaller retained records.
"""
from collections import Counter
from itertools import combinations
import json
import math
from pathlib import Path
from statistics import median

from repro_config import EXPECTED_SOLVERS

SOLVERS = ('DAQP', 'OSQP', 'PIQP', 'ProxQP')
OBJ, FEAS, KKT = 1e-6, 1e-7, 1e-9
COUNT_KEYS = ('n_expected', 'n_attempted', 'n_ok', 'n_failed', 'n_unattempted',
              'n_initialization', 'n_initialization_failed', 'n_outside_numerical_gate')


def _require(condition, message):
    if not condition:
        raise ValueError(message)


def _same(actual, expected, key):
    if isinstance(expected, float) and isinstance(actual, (int, float)):
        valid = math.isclose(actual, expected, rel_tol=1e-12, abs_tol=1e-15)
    else:
        valid = actual == expected
    _require(valid, f'inconsistent {key}: {actual!r} vs {expected!r}')


def _number(value):
    _require(isinstance(value, (int, float)) and not isinstance(value, bool)
             and math.isfinite(value), 'non-finite or missing numerical evidence')
    return value


def _force_distance(a, b):
    x, y = a['first_control_N'], b['first_control_N']
    _require(len(x) == len(y) == 12, 'expected four three-component contact forces')
    return max(abs(_number(i)-_number(j)) for i,j in zip(x,y))


def _reference(item, n, horizon, seed):
    p, c = item['perturbation'], item['reference_checks']
    ref = c['steps']
    _same((p['steps'], p['horizon'], p['seed'], len(ref), len(p['reference_attempts'])),
          (n, horizon, seed, n, n), 'trajectory dimensions')
    _same((c['kkt_tolerance'], c['strictly_interior_slack_N']), (KKT, 1e-7), 'reference tolerances')
    kkt = 0.
    interior = 0
    force = 0.
    for i, (a, r) in enumerate(zip(p['reference_attempts'], ref)):
        _same((a['step'], a['exitflag'], r['index']), (i, 1, i), 'trajectory step')
        _require(0 <= _number(a['rel_ineq_violation']) <= FEAS, 'infeasible DAQP trajectory')
        _number(a['objective'])
        _number(r['objective'])
        residuals = r['kkt_residuals']
        for key in ('inequality_violation_N', 'stationarity_inf', 'dual_violation', 'complementarity_inf'):
            value = _number(residuals[key])
            _require(0 <= value <= KKT, f'KKT residual outside tolerance at step {i}')
            kkt = max(kkt, value)
        interior += _number(r['minimum_unconstrained_slack_N']) > 1e-7
        force = max(force, _force_distance(a, r))
    _same(c['strictly_interior_count'], interior, 'strictly interior steps')
    step = _number(p['median_rel_step'])
    return dict(sigma=_number(p['sigma']), median_rel_step=step, step_percent=100*step,
                strictly_interior_count=interior, kkt_residual_max=kkt,
                trajectory_first_control_error_inf_N_max=force)


def _check_attempt(row, phase, index):
    _same((row['phase'], row['index']), (phase, index), 'phase or step order')
    _require(_number(row['ms']) >= 0, 'negative latency')


def _score(row, ref):
    _same(row['solver_declared_success'], True, 'solver status')
    f = ref['objective']
    gap = abs(_number(row['objective']) - f) / max(1., abs(f))
    primal = _number(row['rel_ineq_violation'])
    _require(primal >= 0, 'negative normalized violation')
    force = _force_distance(row, ref)
    # The force bounds in this SRBD sequence have ||h||_inf = 250 N.
    _same(row['constraint_violation_N'], 250.*primal, 'constraint violation')
    _same(row['relative_objective_distance'], gap, 'objective distance')
    _same(row['first_control_error_inf_N'], force, 'force error')
    _same(row['passes_numerical_gate'], gap <= OBJ and primal <= FEAS, 'per-step gate')


def _counts(rows, expected):
    n = sum(r['status'] == 'ok' for r in rows)
    _require(len(rows) <= expected, 'more attempts than planned')
    return dict(n_expected=expected, n_attempted=len(rows), n_ok=n,
                n_failed=len(rows)-n, n_unattempted=expected-len(rows))


def _leg(repetitions, ref, persistent, chained):
    """Reduce one leg. Initialization is checked but excluded from quality and timing."""
    rows, init, times, iterations = [], [], [], []
    for record in repetitions:
        if record is None:  # runner exception before any leg could be returned
            continue
        initial, attempts = record['initialization'], record['attempts']
        _same(len(initial), int(persistent), 'initialization count')
        for phase, group in [('initialization', initial), ('measurement', attempts)]:
            for i, a in enumerate(group):
                _check_attempt(a, phase, i)
                if a['status'] == 'ok':
                    _score(a, ref[i])
        failed_init = any(a['status'] != 'ok' for a in initial)
        if failed_init:
            _require(not attempts, 'chain continued after failed initialization')
        elif chained:
            _require(attempts and all(a['status']=='ok' for a in attempts[:-1]),
                     'chain continued after failed step')
            _require(len(attempts)==len(ref) or attempts[-1]['status']!='ok',
                     'unexplained early end of persistent chain')
        else:
            _same(len(attempts), len(ref), 'independent attempts')
        c = _counts(attempts, len(ref))
        for k,v in c.items():
            _same(record[k], v, k)
        complete = not failed_init and c['n_ok']==len(ref)
        _same(record['complete'], complete, 'leg completeness')
        time = median(a['ms'] for a in attempts) if complete else None
        _same(record['median_ms'], time, 'leg median')
        if complete:
            times.append(time)
            it = [a['iterations'] for a in attempts if a['iterations'] is not None]
            if it:
                iterations.append(median(it))
        rows.extend(attempts)
        init.extend(initial)
    ok = [a for a in rows if a['status']=='ok']
    complete = len(times)==len(repetitions)
    def peak(key):
        return max((a[key] for a in ok), default=None)
    return dict(**_counts(rows,len(ref)*len(repetitions)), complete=complete,
                n_initialization=len(init), n_initialization_failed=sum(a['status']!='ok' for a in init),
                statuses=dict(Counter(a['status'] for a in rows)),
                median_ms=median(times) if complete else None,
                median_iters=median(iterations) if complete and len(iterations)==len(times) else None,
                obj_gap_max=peak('relative_objective_distance'), primal_violation_max=peak('rel_ineq_violation'),
                constraint_violation_N_max=peak('constraint_violation_N'),
                first_control_error_inf_N_max=peak('first_control_error_inf_N'),
                n_outside_numerical_gate=sum(not a['passes_numerical_gate'] for a in ok))


def _comparison(legs, quality, counts):
    active = {k:v for k,v in legs.items() if v is not None}
    complete = all(leg['complete'] for leg in active.values())
    valid = complete and all(leg['n_outside_numerical_gate']==0 for leg in active.values())
    for name, leg in active.items():
        counts.update({k:leg[k] for k in COUNT_KEYS})
        if complete:
            for key, short in [('obj_gap_vs_reference','obj_gap_max'),
                               ('first_control_error_inf_N_max','first_control_error_inf_N_max'),
                               ('primal_violation_max','primal_violation_max'),
                               ('constraint_violation_N_max','constraint_violation_N_max'),
                               ('n_outside_numerical_gate','n_outside_numerical_gate')]:
                _same(quality[key][name], leg[short], key)
    if complete:
        _same(quality['quality_comparable'], valid, 'comparison gate')
    status = 'failed' if not complete else ('ok' if valid else 'quality_mismatch')
    return dict(status=status, complete=complete, quality_comparable=valid, legs=legs)


def _ratio(out, num, den, key='median_ms'):
    legs = out['legs']
    if not out['quality_comparable'] or legs[den] is None:
        return None
    return legs[num][key] / legs[den][key] if legs[den][key] else None


def _solver(row, name, item, reps, generic, counts):
    is_piqp = not generic and name=='PIQP'
    names = ('cold','warm') if generic else ('cold','reset','warm')
    grouped = {leg:[] for leg in names}
    runs = row['generic_repetitions' if generic else 'repetitions']
    _same(len(runs), reps, 'repetition count')
    guesses = 0
    for i,r in enumerate(runs):
        if not generic:
            _same(r['repetition'], i, 'repetition index')
        if 'error' in r:
            for values in grouped.values():
                values.append(None)
            continue
        integrity = r['input_integrity']
        _require(integrity['unchanged'] and integrity['before']==integrity['after']
                 ==item['perturbation']['problem_hashes'], 'different QP inputs')
        batch = r if generic else r['legs']
        if generic:
            supplied = max(0, len(batch['warm']['attempts'])-1)
            _same(r['n_guessed'], supplied, 'initvals count')
            guesses += supplied
        if is_piqp:
            _same(batch['warm'], None, 'unavailable PIQP warm leg')
        for key in names:
            grouped[key].append(batch[key])
    ref = item['reference_checks']['steps']
    legs = {k:None if k=='warm' and is_piqp else _leg(grouped[k], ref, not generic and k!='cold', k!='cold')
            for k in names}
    out = _comparison(legs,row.get('generic_quality') if generic else row,counts)
    prefix = 'generic_' if generic else ''
    _same(row[prefix+'complete'], out['complete'], 'solver completeness')
    for leg, record in legs.items():
        _same(row.get(prefix+leg+'_ms'), record['median_ms'] if record and out['complete'] else None,
              prefix+leg+' median')
    if generic:
        out.update(n_guessed=guesses, speedup=_ratio(out,'cold','warm'))
        _same(row['generic_speedup'],out['speedup'],'initvals ratio')
    else:
        _same(row['warm_leg_available'], not is_piqp, 'native warm API')
        _same(row['status'], out['status'], 'native status')
        out.update(setup_reuse=_ratio(out,'cold','reset'), warm_start=_ratio(out,'reset','warm'),
                   total=_ratio(out,'cold','warm'))
        for key in ('setup_reuse','warm_start','total'):
            _same(row[key],out[key],key)
    return out


def _probe(row, interval, ref, reps, counts):
    _same(row['check_termination'], int(interval), 'OSQP interval')
    legs = {}
    for name in ('reset','warm'):
        data = row[name]
        _same(len(data['repetitions']), reps, 'probe repetitions')
        legs[name] = _leg(data['repetitions'],ref,True,True)
        for k in ('complete','median_ms','median_iters'):
            _same(data[k],legs[name][k],'probe '+k)
    out = _comparison(legs,row['quality'],counts)
    out.update(warm_start=_ratio(out,'reset','warm'), iter_ratio=_ratio(out,'reset','warm','median_iters'))
    _same(row['ratio_valid'], out['quality_comparable'], 'OSQP ratio eligibility')
    for key in ('complete','warm_start','iter_ratio'):
        _same(row[key],out[key],'within-interval '+key)
    return out


def _sequence(item, meta, counts, seed=None):
    main = seed is None
    n = meta['steps'] if main else meta['ws_steps']
    reps = meta['reps'] if main else 1
    out = _reference(item,n,meta['horizon'],0 if main else seed)
    _same(set(item['results']),set(SOLVERS),'controlled solver roster')
    for category in ('native','initvals'):
        counter = counts[category if main else 'seed_'+category]
        out[category] = {s:_solver(item['results'][s],s,item,reps,category=='initvals',counter) for s in SOLVERS}
    if main:
        ref = item['reference_checks']['steps']
        _same(item['reference_objectives'],[r['objective'] for r in ref],'step objectives')
        probes = item['osqp_check_termination']
        _same(set(probes),{'1','25'},'OSQP intervals')
        out['osqp'] = {ct:_probe(probes[ct],ct,ref,reps,counts['osqp']) for ct in ('25','1')}
    else:
        _same(item['step'],out['median_rel_step'],'seed perturbation')
        _same(out['sigma'],meta['ws_sigma'],'seed sigma')
    return out


def _one_shot(cell, repeats, warmup, counts):
    rows, warm = cell['attempts'], cell['warmup']
    missing = cell['status']=='not_available'
    _same((len(rows),len(warm)),(0,0) if missing else (repeats,warmup),'seed sample counts')
    worst = 0.
    for phase, records in (('warmup',warm),('measurement',rows)):
        for i,a in enumerate(records):
            _check_attempt(a,phase,i)
            if a['status']=='ok':
                _same(a['solver_found'],True,'seed solver status')
                _number(a['objective'])
                if phase=='measurement':
                    worst = max(worst,_number(a['rel_ineq_violation']),
                                _number(a['rel_eq_violation'] or 0.),_number(a['rel_bound_violation'] or 0.))
    c = _counts(rows,repeats)
    failed = sum(a['status']!='ok' for a in warm)
    for k,v in c.items():
        _same(cell.get(k,0),v,'seed '+k)
    _same(cell.get('warmup_failed',0),failed,'seed warmup failures')
    counts.update(c)
    counts.update(n_warmup=len(warm), n_warmup_failed=failed)
    found = c['n_ok']==repeats and not failed
    _same(cell['found'],found,'seed success')
    time = median(a['ms'] for a in rows) if found else None
    _same(cell.get('median_ms'),time,'seed latency')
    return time, worst if c['n_ok'] else None


def _family(data, seed, counts):
    """Common-success cohort only. Exact timing ties share midranks."""
    seeds = seed['seeds']
    _same(len(data['per_seed']),len(seeds),'seed count')
    times, violations = {}, {}
    for s,rows in zip(seeds,data['per_seed']):
        _same(set(rows),set(EXPECTED_SOLVERS),'seed solver roster')
        times[str(s)], violations[str(s)] = {}, {}
        for name,cell in rows.items():
            t,v = _one_shot(cell,seed['repeats'],seed['warmup'],counts)
            violations[str(s)][name] = v
            if t is not None and t>0:
                times[str(s)][name] = t
    common = sorted(set.intersection(*(set(x) for x in times.values())))
    excluded = {name:[s for s in seeds if name not in times[str(s)]]
                for name in EXPECTED_SOLVERS if name not in common}
    orders, ranks, summary = {}, {}, {}
    for s,t in times.items():
        order = sorted(common,key=t.get)
        orders[s] = order
        ranks[s] = {x:1+sum(t[y]<t[x] for y in common)
                    +(sum(t[y]==t[x] for y in common)-1)/2 for x in common}
    for x in common:
        r = [v[x] for v in ranks.values()]
        t = [v[x] for v in times.values()]
        summary[x] = dict(rank_min=min(r),rank_max=max(r),rank_median=median(r),median_ms=median(t),
                          time_spread=max(t)/min(t) if len(t)>1 else None,n_seeds=len(seeds))
    _same(data['summary'],summary,'common-cohort seed ranks')
    order = sorted(common,key=lambda x:summary[x]['rank_median'])
    separated = [[a,b] for a,b in combinations(order,2) if summary[a]['rank_max'] < summary[b]['rank_min']]
    _same(data['separated_pairs'],separated,'separated pairs')
    reversals = []
    for a,b in combinations(common,2):
        faster = [s for s in seeds if times[str(s)][a]<times[str(s)][b]]
        slower = [s for s in seeds if times[str(s)][a]>times[str(s)][b]]
        if faster and slower:
            reversals.append(dict(pair=[a,b],first_faster_seeds=faster,second_faster_seeds=slower))
    return dict(common=common, excluded=excluded, summary=summary, orders_by_seed=orders, ranks_by_seed=ranks,
                rank_reversals=reversals, separated_pairs=separated, primal_violation_max_by_seed=violations,
                common_meeting_primal_target=[x for x in common if all(v[x]<=FEAS for v in violations.values())])


def _seed_summary(data, per_seed, seeds):
    result = {}
    for solver in SOLVERS:
        result[solver] = {}
        for k in ('setup_reuse','warm_start'):
            values = {s:per_seed[str(s)]['native'][solver][k] for s in seeds}
            missing = [s for s,v in values.items() if v is None]
            good = [v for v in values.values() if v is not None]
            summary = dict(median=None,min=None,max=None,n_seeds=len(good),complete=not missing)
            if missing:
                summary.update(missing_seeds=missing)
            else:
                summary.update(median=median(good),min=min(good),max=max(good))
            _same(data[solver][k],summary,'seed warm-start summary')
            result[solver][k] = summary
    return result


def summarize(warm, seed):
    """Return JSON data, raising ValueError on inconsistent recorded comparisons."""
    _same((warm['schema'],seed['schema']),(4,4),'measurement schema')
    _same((warm['obj_tol'],warm['feas_tol']),(OBJ,FEAS),'warm-start gate')
    seeds = seed['seeds']
    _require(warm['sweep'] and warm['steps']>=2 and warm['reps']>0 and seed['ws_steps']>=2
             and seed['repeats']>0 and seeds and len(set(seeds))==len(seeds), 'invalid run dimensions')
    counts = {k:Counter() for k in ('native','initvals','osqp','seed_native','seed_initvals','seed_one_shot')}
    sweep = [_sequence(item,warm,counts) for item in warm['sweep']]
    studies = seed['warmstart']['per_seed']
    _same(set(studies),set(map(str,seeds)),'warm-start seeds')
    per_seed = {str(s):_sequence(studies[str(s)],seed,counts,s) for s in seeds}
    summary = _seed_summary(seed['warmstart']['summary'],per_seed,seeds)
    _same(set(seed['families']),{'wbc','cond_N'+str(seed['horizon'])},'seed families')
    families = {k:_family(v,seed,counts['seed_one_shot']) for k,v in seed['families'].items()}
    return dict(schema=1, protocol=dict(
        steps=warm['steps'], horizon=warm['horizon'], reps=warm['reps'], obj_tol=OBJ, feas_tol=FEAS,
        ratios='All measured steps in all required legs must pass both numerical thresholds.',
        force='Maximum absolute discrepancy over the first 12 force components, in N. No force threshold.',
        initvals='Wrapper cold divided by wrapper with previous primal supplied from step 1. Backends may ignore it.',
        osqp='Reset divided by warm at the same check interval. Initialization is separate.',
        seeds='Timing ranks use complete solver success on every seed. Ties share midranks. See primal checks separately.'),
        counts={k:dict(v) for k,v in counts.items()}, sweep=sweep,
        seed=dict(seeds=seeds, families=families, warm_per_seed=per_seed, warm_summary=summary))


if __name__ == '__main__':
    import argparse
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('run',type=Path)
    directory = parser.parse_args().run
    print(json.dumps(summarize(*(json.loads((directory/name).read_text(encoding='utf-8'))
                                 for name in ('warmstart_controlled.json','seed_study.json'))),
                     allow_nan=False,indent=2))
