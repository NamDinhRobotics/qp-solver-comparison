"""How much of this paper's ordering survives a different random draw?

Every instance elsewhere in the benchmark is generated from a single seed, so
each reported ordering rests on one draw. This script repeats the two
instance families and the warm-start decomposition across several seeds and
reports what moves.

    python seed_study.py --seeds 0,1,2,3,4 --out new-seed-study.json

Three things are measured per seed:

  wbc        the synthetic whole-body instance of `problems.wbc_id`
  cond_N10   the condensed MPC instance of `problems.srbd_mpc`
  warmstart  the cold/reset/warm decomposition of warmstart_controlled.py,
             at one perturbation size

For the two timing families we record each solver's median and the resulting
ordering, then report, per solver, the range of its rank and the spread of its
median time across seeds. A claim of the form "solver A beats solver B" is
only supported if A's worst rank is still better than B's best.

For the one-shot condensed problem the seed changes initial orientation and
linear velocity; the target trajectory is fixed. In the warm-start sequence
the seed also changes the disturbances. Synthetic WBC draws new matrices.
These ranks describe only these families, not the sparse horizon sweep.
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
import warmstart_controlled as wsc  # noqa: E402
import repro_measurement as rm


def dense(A):
    return A.toarray() if hasattr(A, "toarray") else np.asarray(A)


def time_instance(d, repeats, warmup=3):
    """Median time per solver on one instance, through qpsolvers."""
    import qpsolvers
    from qpsolvers import Problem, solve_problem
    A = d.get("A")
    prob = Problem(dense(d["P"]), d["q"], dense(d["G"]), d["h"],
                   dense(A) if A is not None else None,
                   d["b"] if A is not None else None)
    rows = {}
    for s in rm.EXPECTED_SOLVERS:
        rows[s], _ = (rm.measure(prob,solve_problem,repeats,warmup,solver=s)
                      if s in qpsolvers.available_solvers else (rm.missing_solver(repeats),None))
    return rows

def ranking(rows):
    ok = [(s,r["median_ms"]) for s,r in rows.items() if r.get("found") and r.get("median_ms") is not None and np.isfinite(r["median_ms"]) and r["median_ms"]>0]
    return [s for s, _ in sorted(ok, key=lambda kv: kv[1])]


def summarise_family(per_seed):
    return rm.common_seed_summary(per_seed, ranking)

def separated(summary):
    """Pairs whose rank intervals do not overlap, in median-rank order.

    This is the only ordering statement the data supports: A is above B only
    if A's worst rank over the seeds still beats B's best.
    """
    order = sorted(summary, key=lambda s: summary[s]["rank_median"])
    out = []
    for i, a in enumerate(order):
        for b in order[i + 1:]:
            if summary[a]["rank_max"] < summary[b]["rank_min"]:
                out.append([a, b])
    return order, out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--seeds", default="0,1,2,3,4")
    ap.add_argument("--repeats", type=int, default=100)
    ap.add_argument("--ws-steps", type=int, default=60)
    ap.add_argument("--ws-sigma", type=float, default=1e-4)
    ap.add_argument("--warmup",type=int,default=3)
    ap.add_argument("--horizon",type=int,default=10)
    ap.add_argument("--out", default="new-seed-study.json")
    a = ap.parse_args()
    try: seeds = [int(x) for x in a.seeds.split(',')]
    except ValueError:ap.error('seeds must be comma-separated integers')
    if not seeds or len(set(seeds))!=len(seeds) or min(seeds)<0:
        ap.error('seeds must be distinct nonnegative integers')
    if a.repeats<=0 or a.ws_steps<2 or a.warmup<0 or a.horizon<=0 or not np.isfinite(a.ws_sigma) or a.ws_sigma<0:
        ap.error('positive repeats/horizon, ws-steps >= 2 and nonnegative finite sigma/warmup required')
    rm.require_new_output(a.out)

    out = dict(schema=4,seeds=seeds,repeats=a.repeats,horizon=a.horizon,warmup=a.warmup,
               ranking_scope="common fully successful solver cohort on every seed; midranks for exact timing ties",
               ws_sigma=a.ws_sigma, ws_steps=a.ws_steps,
               env=wsc.environment(), families={}, warmstart={})

    for fam, build in (("wbc", lambda s: problems.wbc_id(seed=s)),
                       (f"cond_N{a.horizon}", lambda s: problems.srbd_mpc(
                           horizon=a.horizon, form="condensed", seed=s))):
        per_seed = []
        print(f"\n=== {fam} ===")
        for s in seeds:
            rows = time_instance(build(s),a.repeats,a.warmup)
            per_seed.append(rows)
            print(f"  seed {s}: {' '.join(ranking(rows))}")
        summary = summarise_family(per_seed)
        order, pairs = separated(summary)
        coverage={name:dict(successful_seeds=[seed for seed,rows in zip(seeds,per_seed) if name in ranking(rows)],
                            excluded_seeds=[seed for seed,rows in zip(seeds,per_seed) if name not in ranking(rows)],
                            in_common_cohort=name in summary) for name in rm.EXPECTED_SOLVERS}
        out["families"][fam] = dict(per_seed=per_seed,summary=summary,coverage=coverage,
                                    median_order=order,
                                    separated_pairs=pairs)
        print(f"  {'solver':10s} {'rank':>9s} {'median ms':>10s} {'spread':>8s}")
        for s in order:
            v = summary[s]
            rr = (f"{v['rank_min']}" if v["rank_min"] == v["rank_max"]
                  else f"{v['rank_min']}-{v['rank_max']}")
            sp = f"{v['time_spread']:.2f}x" if v["time_spread"] else "--"
            print(f"  {s:10s} {rr:>9s} {v['median_ms']:10.4f} {sp:>8s}")

    # --- the warm-start decomposition, across the same seeds ---
    print("\n=== warm-start decomposition ===")
    ws = {}
    for s in seeds:
        P, G, h, qs, info = wsc.closed_loop_sequence(
            a.ws_steps,a.horizon,seed=s,sigma=a.ws_sigma)
        checks = wsc.numerical_reference(P,G,h,qs)
        ref = [row['objective'] for row in checks['steps']]
        res, floor = wsc.measure(P, G, h, qs, 1, ref, checks)
        ws[str(s)] = dict(step=info["median_rel_step"],perturbation=info,reference_checks=checks,drift=floor,results=res)
        print(f"  seed {s} (step {info['median_rel_step']*100:.3f}%): " +
              "  ".join(
                  f"{k} {('%.1fx' % v['setup_reuse']) if v.get('setup_reuse') else '-'}"
                  f"/{('%.2fx' % v['warm_start']) if v.get('warm_start') else 'n/a'}"
                  for k, v in ws[str(s)]["results"].items()))
    agg = {}
    for name in ("DAQP", "ProxQP", "OSQP", "PIQP"):
        for key in ("setup_reuse", "warm_start"):
            vals = [ws[str(s)]["results"].get(name, {}).get(key)
                    for s in seeds]
            valid=[v for v in vals if v is not None and np.isfinite(v) and v>0]
            if len(valid)==len(seeds):
                agg.setdefault(name, {})[key] = dict(
                    median=statistics.median(valid),min=min(valid),max=max(valid),n_seeds=len(seeds),complete=True)
            else:
                agg.setdefault(name,{})[key]=dict(median=None,min=None,max=None,n_seeds=len(valid),complete=False,
                    missing_seeds=[s for s,v in zip(seeds,vals) if v is None or not np.isfinite(v) or v<=0])
    out["warmstart"] = dict(per_seed=ws, summary=agg)
    print(f"\n  {'solver':8s} {'setup reuse':>22s} {'warm start':>20s}")
    for name, v in agg.items():
        f = lambda k: (f"{v[k]['median']:.2f} ({v[k]['min']:.2f}-{v[k]['max']:.2f})"
                       if k in v and v[k]["complete"] else "n/a")
        print(f"  {name:8s} {f('setup_reuse'):>22s} {f('warm_start'):>20s}")

    rm.write_json_new(a.out,out)
    print("\nwrote", a.out)


if __name__ == "__main__":
    main()
