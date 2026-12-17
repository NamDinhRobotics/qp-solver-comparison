"""Prospective timing and attained-quality records for the eleven Python backends.

Each attempted call and warmup records solver status, latency, objective and
constraint residuals. Failed attempts are retained separately from successful
latency; complete success does not imply a shared accuracy target. This module
does not measure energy. The two-variable probe includes both wrapper and
solver work and is not an isolated measurement of language-binding overhead.

Usage: python run_bench.py --out /new/path/results.json --repeats 100
"""

import argparse
import json
import os
import platform
import statistics
import sys
import time

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import problems  # noqa: E402

import qpsolvers  # noqa: E402
from qpsolvers import Problem, solve_problem  # noqa: E402
import repro_measurement as rm


# --------------------------------------------------------------------------
def make_problem(d, dense=False):
    """Build a qpsolvers Problem.

    `dense=True` hands the solver dense ndarrays. This matters: some wrappers
    (notably `quadprog`) reject sparse input outright, so feeding a genuinely
    dense problem in sparse format would exclude them for an interface reason
    rather than a numerical one.
    """
    if dense and "P_dense" in d:
        A = d.get("A_dense")
        b = d["b"] if A is not None else None
        return Problem(d["P_dense"], d["q"], d["G_dense"], d["h"], A, b)
    return Problem(d["P"], d["q"], d["G"], d["h"], d["A"], d["b"])


def relative_residual(d, x):
    """Constraint violation normalised by the scale of the constraint data."""
    if x is None:
        return None, None
    G = d["G"].toarray() if hasattr(d["G"], "toarray") else d["G"]
    h = d["h"]
    viol = float(np.max(np.maximum(0.0, G @ x - h))) if G is not None else 0.0
    scale = max(1.0, float(np.max(np.abs(h))))
    eqv = None
    if d.get("A") is not None:
        A = d["A"].toarray() if hasattr(d["A"], "toarray") else d["A"]
        b = d["b"]
        eqv = float(np.max(np.abs(A @ x - b))) / max(1.0, float(np.max(np.abs(b))))
    return viol / scale, eqv


def timed_solves(prob, solver, repeats, warmup=3):
    if solver not in qpsolvers.available_solvers:
        return rm.missing_solver(repeats), None
    return rm.measure(prob, solve_problem, repeats, warmup, record_primal=True, solver=solver)

def quality(sol):
    if sol is None or not getattr(sol, "found", False):
        return dict(found=False)
    out = dict(found=True)
    for name, fn in (("primal_residual", sol.primal_residual),
                     ("dual_residual", sol.dual_residual),
                     ("duality_gap", sol.duality_gap)):
        try:
            v = float(fn())
            out[name] = v if np.isfinite(v) else None
        except Exception:
            out[name] = None
    return out


def summarise(ts):
    ts = sorted(ts)
    k = lambda p: ts[min(len(ts) - 1, int(round(p * (len(ts) - 1))))]
    return dict(n=len(ts), median_ms=statistics.median(ts), mean_ms=statistics.fmean(ts),
                p95_ms=k(0.95), p99_ms=k(0.99), max_ms=ts[-1], min_ms=ts[0])


# --------------------------------------------------------------------------
def bench_instance(d, solvers, repeats, rpath=None, dense=False, warmup=3):
    prob = make_problem(d, dense=dense)
    rows = {}
    for solver in solvers:
        rec, _ = timed_solves(prob, solver, repeats, warmup=warmup)
        rows[solver] = rec
    return rows

def bench_overhead(solvers, repeats=200, warmup=3):
    """Two-variable end-to-end call cost, including wrapper and solver work."""
    # dense input: a two-variable QP is dense, and some wrappers
    # (quadprog) reject sparse matrices outright
    P = np.eye(2)
    q = np.array([1.0, 1.0])
    G = -np.eye(2)
    h = np.zeros(2)
    prob = Problem(P, q, G, h, None, None)
    out = {}
    for s_ in solvers:
        out[s_], _ = timed_solves(prob, s_, repeats, warmup=warmup)
    return out


def bench_proxqp_infeasibility_threshold(horizons):
    """Compare observed native status with numerical feasible witnesses.

    A finite, small-residual solution is a numerical witness; neither it nor
    agreement among floating-point solvers is an exact certificate.
    """
    try:
        import proxsuite
    except ImportError:
        return dict(status="proxsuite_not_available")
    out = {}
    for N in horizons:
        d = problems.srbd_mpc(horizon=N, form="condensed", seed=0)
        P, q, G, h = d["P_dense"], d["q"], d["G_dense"], d["h"]
        prob = Problem(P,q,G,h,None,None)
        ref, failures = {}, {}
        for solver in ("piqp", "daqp", "osqp", "quadprog"):
            if solver not in qpsolvers.available_solvers:
                failures[solver] = 'not_available'
                continue
            try:
                m = rm.check(prob,solve_problem(rm.copy_problem(prob),solver=solver))
                ref[solver] = m
                ref[solver]['numerical_feasible_witness'] = rm.primal_violation(m)<=1e-7
            except Exception as exc:
                failures[solver] = f'{type(exc).__name__}: {exc}'
        # Four feet supporting the nominal 12 kg body. In the condensed
        # problem there are no other constraints on this control sequence.
        support = np.tile([0., 0., 12. * 9.81 / 4.], 4*N)
        max_slack_signed = float(np.max(G @ support - h))
        if max_slack_signed >= 0.:
            raise ValueError('Nominal strict feasibility witness failed')
        sweep = {}
        default_eps = None
        for eps in (1e-4, 1e-5, 1e-6, 1e-8, 0.0):
            row = dict(requested_eps_primal_inf=eps, eps_abs=1e-9, max_iter=20000)
            try:
                qp = proxsuite.proxqp.dense.QP(P.shape[0], 0, G.shape[0])
                observed = float(qp.settings.eps_primal_inf)
                if default_eps is None: default_eps = observed
                qp.settings.eps_primal_inf = eps
                qp.settings.eps_abs = 1e-9
                qp.settings.max_iter = 20000
                qp.init(P,q,None,None,G,None,h)
                qp.solve()
                status = str(qp.results.info.status).split('.')[-1]
                row.update(status=status, iterations=int(qp.results.info.iter),
                           observed_eps_primal_inf=float(qp.settings.eps_primal_inf),
                           max_violation=None, objective=None)
                if status == 'PROXQP_SOLVED':
                    metrics = rm.metrics(P,q,G,h,None,None,qp.results.x)
                    row.update(metrics)
                    row['max_violation'] = float(np.max(G@qp.results.x-h))
            except Exception as exc:
                row.update(status='error', error=f'{type(exc).__name__}: {exc}')
            sweep[f'{eps:g}'] = row
        out[f'N{N}'] = dict(strict_witness=dict(fz_per_foot_N=29.43,
                                max_Gu_minus_h=max_slack_signed),
                            reference_solvers=ref, reference_errors=failures,
                            reference_kind='numerical feasible witnesses',
                            proxqp_sweep=sweep, default_eps_primal_inf=default_eps)
    return out


def bench_infeasible(solvers):
    d = problems.wbc_id(infeasible=True, seed=0)
    prob = make_problem(d, dense=True)
    out = {}
    for s in solvers:
        try:
            sol = solve_problem(rm.copy_problem(prob), solver=s)
            out[s] = dict(found=bool(getattr(sol, "found", False)),
                          x_is_none=sol.x is None, backend_status=rm.backend_status(sol),
                          certificate_checked=False,
                          raised=False)
        except Exception as exc:
            out[s] = dict(found=False, raised=True, exc=type(exc).__name__)
    return out


# --------------------------------------------------------------------------
def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default="results.json")
    ap.add_argument("--repeats", type=int, default=50)
    ap.add_argument("--quick", action="store_true")
    ap.add_argument("--horizons", default=None, help="comma-separated MPC horizons; default 10,20,30,40")
    ap.add_argument("--warmup", type=int, default=3)
    ap.add_argument("--overhead-repeats", type=int, default=200)
    args = ap.parse_args()

    repeats = 5 if args.quick else args.repeats
    try:
        horizons = [int(x) for x in args.horizons.split(',')] if args.horizons else ([10,20] if args.quick else [10,20,30,40])
    except ValueError:
        ap.error('horizons must be comma-separated positive integers')
    if not horizons or len(set(horizons))!=len(horizons) or min(horizons)<1:
        ap.error('horizons must be unique positive integers')
    if args.warmup<0 or args.overhead_repeats<=0:
        ap.error('warmup must be nonnegative and overhead-repeats positive')
    rm.require_new_output(args.out)

    solvers = list(rm.EXPECTED_SOLVERS)
    if repeats <= 0: ap.error("repeats must be positive")
    rpath = None

    env = dict(
        timestamp_utc=time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
        python=sys.version.split()[0],
        platform=platform.platform(),
        processor=platform.processor(),
        numpy=np.__version__,
        qpsolvers=qpsolvers.__version__,
        expected_solvers=solvers,
        available_solvers=sorted(set(qpsolvers.available_solvers) & set(rm.EXPECTED_SOLVERS)),
        missing_solvers=sorted(set(rm.EXPECTED_SOLVERS)-set(qpsolvers.available_solvers)),
        energy_measured=False, horizons=horizons, warmup=args.warmup,
        measurement_profile='quick' if args.quick else 'explicit',
        latency_scope='solve_problem call; conversions/setup performed by wrapper included',
        percentile_method='nearest index round(p*(n-1)), ties to even',
        validation_timed=False,
        repeats=repeats,
        versions={},
    )
    from importlib import metadata as _md
    for mod in ["osqp", "proxsuite", "scs", "clarabel", "daqp", "piqp",
                "qpalm", "quadprog", "highspy", "ecos", "cvxopt",
                "scipy", "matplotlib"]:
        v = None
        try:
            v = _md.version(mod)                      # works without __version__
        except Exception:
            try:
                v = getattr(__import__(mod), "__version__", None)
            except Exception:
                v = None
        if v:
            env["versions"][mod] = v
    for k in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS"):
        env.setdefault("threading", {})[k] = os.environ.get(k)
    try:
        with open("/proc/cpuinfo") as f:
            for line in f:
                if line.startswith("model name"):
                    env["cpu_model"] = line.split(":", 1)[1].strip()
                    break
    except Exception:
        pass

    results = dict(schema=3,protocol_version="audited-prospective-v1",env=env, instances={}, infeasible={},
                   overhead={}, proxqp_threshold={})
    print("solvers:", solvers, flush=True)
    print("energy measurement: disabled", flush=True)

    for N in horizons:
        for form in ("sparse", "condensed"):
            d = problems.srbd_mpc(horizon=N, form=form, seed=0)
            key = d["meta"]["name"]
            print(f"--- {key}  n={d['meta']['n']} "
                  f"n_eq={d['meta']['n_eq']} n_in={d['meta']['n_in']}", flush=True)
            results["instances"][key] = dict(
                meta=d["meta"], problem_hashes=rm.problem_fingerprint(make_problem(d,dense=(form=="condensed"))),
                rows=bench_instance(d, solvers, repeats, rpath,
                                    dense=(form == "condensed"), warmup=args.warmup))

    d = problems.wbc_id(seed=0)
    key = d["meta"]["name"]
    print(f"--- {key}  n={d['meta']['n']} "
          f"n_eq={d['meta']['n_eq']} n_in={d['meta']['n_in']}", flush=True)
    results["instances"][key] = dict(meta=d["meta"], problem_hashes=rm.problem_fingerprint(make_problem(d,dense=True)),
                                     rows=bench_instance(d, solvers,
                                                         repeats * 4, rpath,
                                                         dense=True, warmup=args.warmup))

    print("--- two-variable end-to-end solve ---", flush=True)
    results["overhead"] = bench_overhead(solvers,args.overhead_repeats,warmup=args.warmup)

    print("--- infeasible probe ---", flush=True)
    results["infeasible"] = bench_infeasible(solvers)

    print("--- proxqp infeasibility-threshold study ---", flush=True)
    results["proxqp_threshold"] = bench_proxqp_infeasibility_threshold(horizons)

    rm.write_json_new(args.out,results)
    print("wrote", args.out, flush=True)


if __name__ == "__main__":
    main()
