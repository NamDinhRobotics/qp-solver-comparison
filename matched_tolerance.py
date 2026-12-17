"""Sensitivity to tighter solver-specific settings and numerical references.

An equal epsilon is not an equal stopping rule. Record the exact requested
settings and the attained residuals for each attempted call. Objective scores
use a feasible, agreeing, leave-one-out numerical reference with at least two
other solvers. This agreement heuristic is not an optimality certificate.
Unavailable or disagreeing references yield null scores, never zero error.
"""
import argparse, json, os, statistics, sys, time
import numpy as np, scipy.sparse as sp
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import platform
import problems, qpsolvers
from qpsolvers import Problem, solve_problem
import repro_measurement as rm

# "A common epsilon" is not one setting: each solver spells its stopping
# rule differently and the mapping is stated here rather than implied. Every
# solver that exposes an absolute tolerance gets 1e-9; iteration caps are
# raised only where the default cap would bind before the tolerance does.
EPS = 1e-9
TOL = {"osqp": dict(eps_abs=EPS, eps_rel=EPS, max_iter=100000),
       "scs": dict(eps_abs=EPS, eps_rel=EPS),
       "qpalm": dict(eps_abs=EPS, eps_rel=EPS, max_iter=100000),
       "proxqp": dict(eps_abs=EPS, eps_rel=EPS),
       "piqp": dict(eps_abs=EPS, eps_rel=EPS),
       "clarabel": dict(tol_gap_abs=EPS, tol_gap_rel=EPS, tol_feas=EPS),
       "ecos": dict(abstol=EPS, reltol=EPS, feastol=EPS),
       "cvxopt": dict(abstol=EPS,reltol=EPS,feastol=EPS),
       "highs": dict(primal_feasibility_tolerance=EPS,
                     dual_feasibility_tolerance=EPS),
       "daqp": dict(primal_tol=EPS)}
# The quadprog wrapper exposes no tolerance setting here. Both modes use
# its defaults; the absence of a knob is not a claim of exact arithmetic.

REF_SOLVERS = ("clarabel", "piqp", "daqp", "quadprog")


SOLVER_MODULES = ("osqp", "proxsuite", "piqp", "daqp", "scs", "clarabel",
                  "qpalm", "ecos", "cvxopt", "quadprog", "highspy")


def solver_versions():
    return rm.version_map((*SOLVER_MODULES, 'numpy', 'scipy', 'qpsolvers'))

def reference(prob, Pd=None, q=None, diagnostics=None):
    """Consensus heuristic, not a mathematical certificate. Require >=2 feasible references."""
    vals = {}
    if diagnostics is None: diagnostics = {}
    for solver in REF_SOLVERS:
        if solver not in qpsolvers.available_solvers:
            diagnostics[solver] = dict(status='not_available')
            continue
        try:
            sol = solve_problem(rm.copy_problem(prob),solver=solver,**TOL.get(solver,{}))
            m = rm.check(prob, sol)
            feasible = rm.primal_violation(m) <= 1e-7
            diagnostics[solver] = dict(status='accepted' if feasible else 'infeasible_residual', metrics=m, settings=TOL.get(solver,{}))
            if feasible:
                vals[solver] = m['objective']
        except Exception as exc:
            diagnostics[solver] = dict(status='failed', error=f'{type(exc).__name__}: {exc}')
    return rm.independent_reference(vals)

def run(d, dense, label, out, repeats=60, warmup=3):
    P,q,G,h = (d["P_dense"],d["q"],d["G_dense"],d["h"]) if dense else \
              (d["P"],d["q"],d["G"],d["h"])
    A = d.get("A_dense") if dense else d.get("A")
    b = d["b"] if A is not None else None
    prob = Problem(P,q,G,h,A,b)
    Pd = d["P_dense"] if dense else d["P"].toarray()
    diagnostics = {}
    ref, ref_vals, ref_spread = reference(prob, Pd, q, diagnostics)
    print(f"\n=== {label}: global numerical consensus {ref!r}; accepted references {len(ref_vals)} ===")
    for rs, rv in sorted(ref_vals.items()):
        print(f"      reference {rs:10s} {rv:.12f}")
    print(f"{'solver':10s} {'default ms':>11s} {'tol 1e-9 ms':>12s} {'objdist@def':>12s} {'objdist@tol':>12s}")
    rows={}
    for s in rm.EXPECTED_SOLVERS:
        rec={}
        # Leave-one-out removes self-inclusion. Preserve the global consensus
        # separately; if <2 remain, no independent score is asserted.
        independent, used, spread = rm.independent_reference(ref_vals, excluded=s)
        for mode,kw in (("default",{}),("matched",TOL.get(s,{}))):
            row, _ = (rm.measure(prob, solve_problem, repeats, warmup, record_primal=True, solver=s, **kw)
                      if s in qpsolvers.available_solvers else (rm.missing_solver(repeats),None))
            row['requested_settings'] = kw
            row['score_definition']='absolute objective difference divided by max(1, abs(reference)); subopt is a legacy field name'
            row['matched_settings_available'] = s in TOL
            row['reference_kind'] = 'leave-one-out numerical consensus; not an optimality certificate'
            row['reference_available'] = independent is not None
            for attempt in row['attempts']:
                if attempt['status'] == 'ok':
                    attempt['attained_primal_target'] = rm.primal_violation(attempt)<=EPS
                    attempt['objective_distance'] = abs(attempt['objective']-independent)/max(1.,abs(independent)) if independent is not None else None
            row['n_primal_target'] = sum(r.get('attained_primal_target',False) for r in row['attempts'])
            row['attained_primal_target'] = row['found'] and row['n_primal_target']==repeats
            row['reference_solvers'] = used
            row['reference_spread'] = spread
            row['reference_leave_one_out'] = independent
            if row['found']:
                row['ms'] = row['median_ms']
                row['subopt'] = max(abs(r['objective']-independent)/max(1.,abs(independent)) for r in row['attempts']) if independent is not None else None
                row['signed_gap_min'] = min((r['objective']-independent)/max(1.,abs(independent)) for r in row['attempts']) if independent is not None else None
            rec[mode]=row

        rows[s]=rec
        d0,d1=rec.get("default",{}),rec.get("matched",{})
        f=lambda v: "--" if v is None else (f"{v:.2e}" if isinstance(v,float) else str(v))
        print(f"{s:10s} {d0.get('ms',float('nan')):11.3f} {d1.get('ms',float('nan')):12.3f} "
              f"{f(d0.get('subopt')):>12s} {f(d1.get('subopt')):>12s}")
    out[label]=dict(reference=ref,
                    reference_kind="numerical consensus, leave-one-out per tested solver",
                    reference_diagnostics=diagnostics,
                    reference_feasibility_threshold=1e-7, reference_spread_threshold=1e-7,
                    problem_hashes=rm.problem_fingerprint(prob), repeats=repeats, warmup=warmup,
                    reference_solvers={k: float(v) for k, v in ref_vals.items()},
                    reference_spread=ref_spread, eps=EPS,
                    tolerance_settings={k: v for k, v in TOL.items()},
                    rows=rows)

def main():
    ap=argparse.ArgumentParser()
    ap.add_argument('--out',default='matched_tolerance.json')
    ap.add_argument('--repeats',type=int,default=60)
    ap.add_argument('--warmup',type=int,default=3)
    ap.add_argument('--horizon',type=int,default=40)
    a=ap.parse_args()
    if a.repeats<=0 or a.horizon<=0 or a.warmup<0:
        ap.error('positive repeats/horizon and nonnegative warmup required')
    rm.require_new_output(a.out)
    out={}
    run(problems.srbd_mpc(horizon=a.horizon,form='sparse',seed=0),False,f'sparse_N{a.horizon}',out,a.repeats,a.warmup)
    run(problems.wbc_id(seed=0),True,'wbc',out,a.repeats,a.warmup)
    out['env']=dict(platform=platform.platform(),machine=platform.machine(),
                    python=platform.python_version(),qpsolvers=qpsolvers.__version__,
                    versions=solver_versions(),expected_solvers=list(rm.EXPECTED_SOLVERS),
                    available_solvers=sorted(qpsolvers.available_solvers))
    rm.write_json_new(a.out,out)
    print('wrote',a.out)

if __name__=='__main__':
    main()
