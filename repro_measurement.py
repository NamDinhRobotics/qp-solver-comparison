"""Prospective measurement utilities. Never rewrite historical measurements.

Solver-declared success, finite primal/objective, and attainment of a stated
feasibility threshold are distinct. Default-setting comparisons keep the
attained residual visible; no hidden 1e-9 filter is imposed on default solvers.
All validation runs after the measured call; validation cost is not timed.
"""
from importlib import metadata
import math
import hashlib
import copy
import json
import os
import pathlib
import tempfile
import statistics
import time
import numpy as np

from repro_config import EXPECTED_SOLVERS, DISTRIBUTIONS
DIST = DISTRIBUTIONS

def version(name):
    try:
        return metadata.version(DIST.get(name, name))
    except metadata.PackageNotFoundError:
        return None

def version_map(names):
    return {n: version(n) for n in names}

def finite_solution(x, n):
    try:
        a = np.asarray(x, dtype=float)
        return a.shape == (n,) and bool(np.isfinite(a).all())
    except (TypeError, ValueError):
        return False

def metrics(P, q, G, h, A, b, x):
    if not finite_solution(x, len(q)):
        raise ValueError('invalid primal shape or non-finite primal')
    x = np.asarray(x, dtype=float)
    f = float(.5 * x @ (P @ x) + q @ x)
    def residual(M, rhs, inequality):
        if M is None or rhs is None or len(rhs) == 0:
            return None
        v = np.asarray(M @ x - rhs).ravel()
        if not np.isfinite(v).all():
            raise ValueError('non-finite residual')
        return float((max(0., v.max()) if inequality else np.abs(v).max()) / max(1., np.abs(rhs).max()))
    if not math.isfinite(f):
        raise ValueError('non-finite objective')
    return dict(objective=f, rel_ineq_violation=residual(G,h,True), rel_eq_violation=residual(A,b,False))

def check(prob, sol):
    if not getattr(sol, 'found', False):
        raise ValueError('solver did not report found')
    value = metrics(prob.P, prob.q, prob.G, prob.h, prob.A, prob.b, sol.x)
    # Bounds are part of qpsolvers.Problem and cannot be omitted from quality.
    x = np.asarray(sol.x, dtype=float)
    lower, upper = getattr(prob, 'lb', None), getattr(prob, 'ub', None)
    violation = 0.0
    present = False
    for rhs, sign in ((lower, -1.), (upper, 1.)):
        if rhs is None:
            continue
        rhs = np.asarray(rhs, dtype=float)
        if rhs.shape != x.shape or np.isnan(rhs).any():
            raise ValueError('invalid bound vector')
        finite = np.isfinite(rhs)
        if finite.any():
            present = True
            violation = max(violation, float(np.max(sign * (x[finite]-rhs[finite]))) / max(1., float(np.abs(rhs[finite]).max())))
    value['rel_bound_violation'] = max(0., violation) if present else None
    return value

def latency(ts):
    if not ts:
        return None
    a=sorted(ts)
    k=lambda p:a[int(round(p*(len(a)-1)))]
    return dict(n=len(a), median_ms=statistics.median(a), mean_ms=statistics.fmean(a), p95_ms=k(.95), p99_ms=k(.99), min_ms=a[0], max_ms=a[-1])

def measure(prob, solve, repeats, warmup=3, *, record_primal=False, **kwargs):
    """Collect all attempted calls; mixed success never appears as status=ok."""
    if repeats <= 0 or warmup < 0:
        raise ValueError('invalid repetition count')
    # Isolate each backend from the caller and from the next backend. Retain an
    # immutable numerical snapshot for validation; fingerprint once before and
    # after the group, outside every measured interval.
    original=copy_problem(prob)
    prob=copy_problem(prob)
    before=problem_fingerprint(original)
    rows=[]; warm=[]; last=None
    for i in range(warmup+repeats):
        t=time.perf_counter_ns(); sol=None; err=None
        try:
            sol=solve(prob, **kwargs)
        except Exception as exc:
            err=f'{type(exc).__name__}: {exc}'
        ms=(time.perf_counter_ns()-t)*1e-6
        rec=dict(index=i if i<warmup else i-warmup, phase='warmup' if i<warmup else 'measurement', ms=ms,status='error' if err else 'not_found')
        if sol is not None:
            rec['solver_found'] = bool(getattr(sol, 'found', False))
            rec['backend_status'] = backend_status(sol)
        if err:
            rec['error']=err
        else:
            try:
                rec.update(check(original,sol)); rec['status']='ok'
                if record_primal:
                    rec['x'] = np.asarray(sol.x, dtype=float).tolist()
                for k in ('primal_residual','dual_residual','duality_gap'):
                    try:
                        v=float(getattr(sol,k)());rec[k]=v if math.isfinite(v) else None
                    except Exception:
                        rec[k]=None
                if i>=warmup: last=sol
            except (ValueError,TypeError,AttributeError) as exc:
                rec['status']='invalid' if getattr(sol,'found',False) else 'not_found'
                rec['error']=str(exc)
        (warm if i<warmup else rows).append(rec)
    after=problem_fingerprint(prob)
    changed=before!=after
    if changed:
        for row in warm+rows:
            row['pre_integrity_status']=row['status']
            row['status']='invalid_input_mutation'
            row['input_integrity_error']='backend changed numerical problem data during this group'
        last=None
    good=[r for r in rows if r['status']=='ok']; bad=[r for r in rows if r['status']!='ok']
    result=dict(input_integrity=dict(unchanged=not changed,before=before,after=after),n_expected=repeats,n_attempted=repeats,n_ok=len(good),n_failed=len(bad),warmup=warm,attempts=rows,
                success_latency=latency([r['ms'] for r in good]),failed_latency=latency([r['ms'] for r in bad]),
                all_attempt_latency=latency([r['ms'] for r in rows]))
    statuses={r['status'] for r in rows}
    result['warmup_failed']=sum(r['status']!='ok' for r in warm)
    result['status']='ok' if len(good)==repeats and not result['warmup_failed'] else ('partial_failure' if good else ('not_found' if statuses=={'not_found'} else 'error'))
    result['found']=result['status']=='ok'
    if result['found']:
        result.update(result['success_latency'])
        for k in ('rel_ineq_violation','rel_eq_violation','rel_bound_violation','primal_residual','dual_residual','duality_gap'):
            vals=[abs(r[k]) for r in good if r.get(k) is not None]
            result[k]=max(vals) if vals else None
            result[k+'_n_available']=len(vals)
        result['quality_scope']='max_abs_over_all_successful_measured_attempts'
    result['quality_summary'] = quality_summary(good)
    return result,last

def native_primal(P,q,G,h,x,ok,label,feasibility_tol=None):
    if not ok:
        raise ValueError(f'{label}: backend did not report success')
    value = metrics(P,q,G,h,None,None,x)
    if feasibility_tol is not None and primal_violation(value)>feasibility_tol:
        raise ValueError(f'{label}: primal violation exceeds {feasibility_tol:g}')
    return value['objective']

def common_seed_summary(per_seed, ranker):
    """Only compare solvers with valid observations on EVERY seed."""
    if not per_seed:
        raise ValueError('empty seed study')
    common=set.intersection(*(set(ranker(rows)) for rows in per_seed))
    ranks={s:[] for s in common}; times={s:[] for s in common}
    for rows in per_seed:
        order=[s for s in ranker(rows) if s in common]
        for s in order:
            t=rows[s]['median_ms']
            positions=[i+1 for i,k in enumerate(order) if rows[k]['median_ms']==t]
            ranks[s].append(statistics.mean(positions)); times[s].append(t)
    return {s:dict(rank_min=min(ranks[s]),rank_max=max(ranks[s]),rank_median=statistics.median(ranks[s]),median_ms=statistics.median(times[s]),time_spread=max(times[s])/min(times[s]) if len(times[s])>1 and min(times[s])>0 else None,n_seeds=len(per_seed)) for s in sorted(common)}

def independent_reference(values, excluded=None, spread_tol=1e-7):
    """Agreement heuristic, not an optimality certificate."""
    vals={k:v for k,v in values.items() if k!=excluded and math.isfinite(v)}
    if len(vals)<2:
        return None, vals, None
    f=statistics.fmean(vals.values()); spread=max(abs(v-f) for v in vals.values())/max(1.,abs(f))
    return (f if spread<=spread_tol else None),vals,spread


def primal_violation(row):
    return max((row.get(k) or 0.) for k in ('rel_ineq_violation','rel_eq_violation','rel_bound_violation'))


def quality_summary(rows):
    keys = ('rel_ineq_violation','rel_eq_violation','rel_bound_violation',
            'primal_residual','dual_residual','duality_gap')
    result = {'scope':'all successful measured attempts'}
    for key in keys:
        vals = [abs(r[key]) for r in rows if r.get(key) is not None]
        result[key] = max(vals) if vals else None
        result[key+'_n_available'] = len(vals)
    return result


def backend_status(sol):
    """Keep native status when the wrapper exposes one; absence remains explicit."""
    extras = getattr(sol, 'extras', None)
    if not isinstance(extras, dict):
        return None
    out = {}
    for key in ('status','status_val','exitflag','exit_flag','flag','info','model_status'):
        if key not in extras:
            continue
        value = extras[key]
        if isinstance(value, (str,int,bool)):
            out[key] = value
        elif isinstance(value, float) and math.isfinite(value):
            out[key] = value
        else:
            for field in ('status','status_val','exitflag','flag'):
                v = value.get(field) if isinstance(value,dict) else getattr(value,field,None)
                if v is not None:
                    out[key+'.'+field] = str(v)
    return out or None


def missing_solver(repeats):
    return dict(status='not_available', found=False, n_expected=repeats,
                n_attempted=0, n_ok=0, n_failed=0, n_unattempted=repeats,
                attempts=[], warmup=[], error='backend not listed by qpsolvers.available_solvers')


def problem_fingerprint(prob):
    """Hash actual double-precision arrays, independently of sparse storage layout."""
    result = {}
    for key in ('P','q','G','h','A','b','lb','ub'):
        value = getattr(prob,key,None)
        if value is None:
            result[key] = None
            continue
        if hasattr(value,'toarray'):
            value = value.toarray()
        value = np.ascontiguousarray(value, dtype='<f8')
        digest = hashlib.sha256()
        digest.update(json.dumps(list(value.shape), separators=(',',':')).encode())
        digest.update(b'\0')
        digest.update(value.tobytes(order='C'))
        result[key] = dict(shape=list(value.shape), dtype='<f8', sha256=digest.hexdigest())
    return result


def require_new_output(path):
    path = pathlib.Path(path)
    if os.path.lexists(path):
        raise FileExistsError(f'refusing to overwrite existing output: {path}')
    if not path.parent.is_dir():
        raise FileNotFoundError(f'output directory does not exist: {path.parent}')


def write_json_new(path, value):
    """Publish strict JSON without overwriting an existing file, including on races."""
    path = pathlib.Path(path)
    require_new_output(path)
    payload = json.dumps(value, indent=2, allow_nan=False)+'\n'
    tmp = None
    try:
        with tempfile.NamedTemporaryFile('w', encoding='utf-8', dir=path.parent, delete=False) as f:
            tmp = pathlib.Path(f.name)
            f.write(payload)
            f.flush()
            os.fsync(f.fileno())
        os.link(tmp, path)  # fails atomically if a concurrent writer published first
    finally:
        if tmp is not None:
            tmp.unlink(missing_ok=True)


def copy_problem(prob):
    """Keep qpsolvers' type while taking ownership of mutable numeric inputs."""
    out=copy.copy(prob)
    for key in ('P','q','G','h','A','b','lb','ub'):
        value=getattr(prob,key,None)
        if value is not None:
            value=value.copy() if hasattr(value,'copy') else np.array(value,copy=True)
        setattr(out,key,value)
    return out
