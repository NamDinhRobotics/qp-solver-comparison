"""Numerics checked offline, independent of any clock or status-only ranking."""

from collections import Counter
import math
import statistics as st

import numpy as np
from scipy.linalg import cho_factor, cho_solve
from scipy.sparse import csc_matrix
import reference_qp

from .design import MODES, SOLVERS, require, sparse

PRIMAL = 1e-7
OBJECTIVE = 1e-6


def norm(x):
    return float(np.max(np.abs(x), initial=0.))


def reference(a, q):
    # Clarabel suggests a working set. Direct linear solves refine it, checking
    # all five KKT conditions to 1e-9 absolute. None of the timed solvers enters.
    problem = {'P_dense': a['P'], 'G_dense': a['G'], 'A_dense': a['A'],
               'q': a['q'], 'h': a['h'], 'b': a['b']}
    return reference_qp.solve(problem, q, with_primal=True)


def quantiles(values):
    """Arithmetic median. Upper sample quantiles use the empirical inverse CDF."""
    if not len(values):
        return {}
    y = sorted(map(float,values))
    return {'median':st.median(y), 'max':y[-1], 'min':y[0],
            **{f'p{label}': y[math.ceil(p * len(y))-1]
               for p,label in ((.99,'99'),(.999,'999')) if len(y)>=1000}}


def codes(array):
    return {str(int(k)):int(v) for k,v in sorted(Counter(array.tolist()).items())}


def fixed_quality(a, rows, n, ref):
    """Evaluate sparse states under their own equations and both forces under
    a single unchanged condensed cost. WBC uses its original equality rows.
    """
    out = {}
    v = np.asarray(ref['x'])
    target = ref['optimum']
    offset = 0.
    if n:
        free = a['x0']
        states = []
        for _ in range(n):
            free = a['lin_A'] @ free
            states.append(free)
        offset = .5 * float(np.tile(a['Q'],n) @ (np.concatenate(states)-a['xref'])**2)
    else:
        offset = .5 * float(np.sum(a['q']**2 / a['P'].diagonal()))
    # Use the sparse constraint matrix for evaluation even for condensed input.
    G = csc_matrix(a['G'])
    h = a['h']
    for sparse_input in (False, True):
        which = np.isin(rows['method'],[0,6]) == sparse_input
        idx = np.flatnonzero(which & (rows['ok']==1))
        if not len(idx):
            continue
        A = sparse(a,'A') if sparse_input else csc_matrix(a['A'])
        b = a['sb'] if sparse_input else a['b']
        width = (25 if sparse_input else 12)*n if n else 30
        for begin in range(0,len(idx),512):
            pos = idx[begin:begin+512]
            x = rows['x'][pos,:width]
            require(np.isfinite(x).all(),'non-finite success')
            u = x[:,-12*n:] if n else x
            obj = .5*np.einsum('ij,ij->i',u@a['P'],u) + u@a['q']
            vi = np.maximum(0.,(G@u.T-h[:,None]).max(axis=0))
            eq = np.abs(A@x.T-b[:,None]).max(axis=0,initial=0.)
            scale = np.maximum(vi/max(1.,norm(h)),eq/max(1.,norm(b)))
            delta = np.abs(obj-target)
            force = np.abs((u-v)[:, :12] if n else (u-v)[:,18:])
            diff = np.abs((u-v) if n else (u-v)[:,18:]).max(axis=1)
            values = {
                'relative_violation':scale,
                'max_inequality_excess':vi,
                'max_equality_error':eq,
                'relative_objective_distance':delta/max(1.,abs(target)),
                'relative_objective_with_constant':delta/max(1.,abs(target+offset)),
                'force_inf_N':diff,
                'first_force_inf_N':force.max(axis=1),
            }
            for key, vec in values.items():
                out.setdefault(key,np.full(len(rows),np.nan))[pos]=vec
    return out


def hot_quality(a, rows):
    """Bound the objective for the actual changing linear term using a
    nonnegative dual witness. Re-solve predetermined steps independently."""
    n=len(a['q'])
    m=len(a['h'])
    h=a['h']
    P=a['P']
    G=csc_matrix(a['G'])
    L=cho_factor(P)
    out={}
    valid = np.flatnonzero((rows['ok']==1)&(rows['dual_code']==0))
    for begin in range(0,len(valid),256):
        pos=valid[begin:begin+256]
        u=rows['x'][pos,:n]
        g=a['g'][pos]
        dual=rows['dual'][pos]
        require(np.isfinite(u).all() and np.isfinite(dual).all(), 'invalid qpOASES witness')
        # qpOASES writes negative multipliers for upper rows. There are no
        # explicit variable bounds. Check unused values and signs separately.
        y=dual[:,:n]
        z=-dual[:,n:]
        require(z.shape[1]==m,'dual shape')
        v=G@u.T-h[:,None]
        up=P@u.T
        obj=.5*np.sum(up*u.T,axis=0)+np.sum(g*u,axis=1)
        grad=g.T+G.T@z.T
        nonneg=np.maximum(0.,z)
        rhs=g.T+G.T@nonneg.T
        lower= -.5*np.sum(rhs*cho_solve(L,rhs),axis=0)-nonneg@h
        vi=np.maximum(0.,v.max(axis=0))
        values={
            'relative_violation':vi/max(1.,norm(h)),
            'max_inequality_excess':vi,
            'dual_sign':np.maximum(0.,-z.min(axis=1)),
            'dual_unused_bounds_inf':np.abs(y).max(axis=1),
            'stationarity_inf':np.abs(up+grad).max(axis=0),
            'complementarity_inf':np.abs(z.T*v).max(axis=0),
            'relative_primal_dual_distance':np.abs(obj-lower)/np.maximum(1.,np.abs(lower)),
        }
        for key,vec in values.items():
            out.setdefault(key,np.full(len(rows),np.nan))[pos]=vec
    sample=[]
    measured=np.flatnonzero(rows['index']>=0)
    choose=sorted(set([0, *(measured[np.linspace(0,len(measured)-1,5,dtype=int)].tolist())]))
    for j in choose:
        ref=reference(a,a['g'][j])
        step=dict(index=int(rows['index'][j]),reference=ref['optimum'],
                  active=ref['active_inequalities'], max_kkt=max(ref['kkt_residuals'].values()))
        if rows['ok'][j]:
            u=rows['x'][j,:n]
            obj=.5*u@P@u+a['g'][j]@u
            step.update(objective=float(obj),
                        relative_gap=float(abs(obj-ref['optimum'])/max(1.,abs(ref['optimum']))),
                        first_force_inf_N=norm(u[:12]-ref['x'][:12]),
                        force_inf_N=norm(u-ref['x']))
        sample.append(step)
    return out,sample


def screen(metrics, count):
    if not metrics:
        return np.zeros(count,dtype=bool)
    require(all(np.isfinite(v[~np.isnan(v)]).all() for v in metrics.values()),'invalid diagnostics')
    v=metrics['relative_violation']<=PRIMAL
    if 'relative_objective_distance' in metrics:
        return v & (metrics['relative_objective_distance']<=OBJECTIVE)
    return (v & (metrics['relative_primal_dual_distance']<=OBJECTIVE)
            & (metrics['dual_sign']<=PRIMAL) & (metrics['dual_unused_bounds_inf']<=PRIMAL))


def describe(rows, quality, indices, deadline=None):
    """Retain raw timings of attempted failures. Never declare a partial winner."""
    group=rows[indices]
    passing=screen(quality,len(rows))[indices]
    measured=group['index']>=0
    tested=measured & (group['total_ns']>=0)
    obs=group[tested]
    selected=indices[measured & (group['ok']==1)]
    method=int(group['method'][0])
    out=dict(method=SOLVERS[method],mode=MODES[group['mode'][0]],mask=int(group['mask'][0]),
             measured=int(measured.sum()), attempted=len(obs),
             successful=int(obs['ok'].sum()), pass_count=int(passing[measured].sum()),
             prelude_calls=int((~measured).sum()), prelude_pass=int(passing[~measured].sum()),
             codes=codes(obs['status']),eligible=bool(passing.all() and group['ok'].all()),
             total_ms=quantiles(obs['total_ns']/1e6), build_ms=quantiles(obs['build_ns']/1e6),
             api_ms=quantiles(obs['api_ns'][obs['api_ns']>=0]/1e6),
             iterations=quantiles(obs['iterations'][obs['iterations']>=0]),
             quality_max={k:float(np.nanmax(v[selected])) for k,v in quality.items()
                          if np.isfinite(v[selected]).any()})
    if 'relative_objective_distance' in quality:
        base=passing[measured]
        shifted=(quality['relative_objective_with_constant'][indices][measured]<=OBJECTIVE)
        shifted &= quality['relative_violation'][indices][measured]<=PRIMAL
        strict=base & (quality['first_force_inf_N'][indices][measured]<=.01)
        out.update(shifted_pass=int(shifted.sum()),first_0p01N_pass=int(strict.sum()))
    if method in (4,5):
        out.update(primal_codes=codes(obs['primal_code']),nWSR=codes(obs['iterations']))
    if deadline:
        out['deadline_ms']=deadline
        out['total_over']=int(np.sum(obs['total_ns']>deadline*1e6))
        out['api_over']=int(np.sum(obs['api_ns']>deadline*1e6))
        out['miss_or_unusable']=int(np.sum(measured & (~passing | (group['total_ns']>deadline*1e6))))
    return out


def case(a, spec):
    n=spec['n']
    rows=a['rows']
    common=dict(n=n,seed=spec['seed'],yaw=spec['yaw'],slot=spec['slot'],file=spec['file'],
                input_sha256=spec['input_sha256'],sha256=spec['sha256'])
    if 'g' in a:
        metrics,check=hot_quality(a,rows)
        common['independent_spots']=check
    else:
        ref=reference(a,a['q'])
        common['reference']={key:ref[key] for key in ('optimum','active_inequalities','kkt_residuals')}
        metrics=fixed_quality(a,rows,n,ref)
    keys=sorted(set(zip(rows['method'].tolist(),rows['mode'].tolist(),rows['mask'].tolist())))
    groups=[]
    for method,mode,mask in keys:
        idx=np.flatnonzero((rows['method']==method)&(rows['mode']==mode)&(rows['mask']==mask))
        groups.append(describe(rows,metrics,idx,(30 if n else 1) if mode in (4,5) else None))
    if any(mode in (0,1,2) for method,mode,mask in keys):
        common['paired_forces']=force_pairs(n,rows,groups)
    return dict(**common,groups=groups), metrics


def force_pairs(n, rows, groups):
    """Compare numerical controls between forms on exactly the same input.
    Report per-component infinity norms for actual calls paired by round.
    """
    out=[]
    for mode in range(3):
        candidates={SOLVERS.index(g['method']):g['total_ms']['median'] for g in groups
                    if MODES.index(g['mode'])==mode and g['eligible']}
        for name,ss,dd in [('PIQP',(0,),(1,)),('fastest',(0,6),(1,2,3,4))]:
            def pick(keys):
                return min(((candidates[i],SOLVERS[i],i) for i in keys if i in candidates),
                           default=(None,None,None))[2]
            s,d=pick(ss),pick(dd)
            if s is None or d is None:
                continue
            def select(m):
                p=rows[(rows['index']>=0)&(rows['method']==m)&(rows['mode']==mode)]
                return p['index'],p['x']
            i,x=select(s)
            j,y=select(d)
            require(np.array_equal(i,j),'cross-form record pairing')
            delta=np.abs(x[:,13*n:25*n]-y[:,:12*n])
            out.append(dict(mode=MODES[mode],selection=name,sparse=SOLVERS[s],
                            condensed=SOLVERS[d],pairs=len(i),vector_max_N=float(delta.max()),
                            first_max_N=float(delta[:,:12].max())))
    return out
