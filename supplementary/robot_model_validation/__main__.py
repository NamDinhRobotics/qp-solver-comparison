"""Alternating Go2 support sets. Each measured call is a fresh qpsolvers solve."""
import argparse
import json
import os
from pathlib import Path
import random

import numpy as np
import qpsolvers
import repro_measurement as rm
from repro_config import EXPECTED_SOLVERS
from wbc_urdf import environment
from .model import build
from .protocol import (CASES, FEASIBILITY, FIELDS, GAP, GO2_HASH, REPEATS,
                       WARMUPS, digest, score)


def execute(out, run, smoke):
    out.mkdir(parents=True, exist_ok=False)
    data = build()
    cases = out/'cases.json'
    samples = out/'attempts.jsonl'
    rm.write_json_new(cases, {k:dict(meta=d['meta'], reference=d['reference'],
                                    arrays={s:d[s].tolist() for s in FIELDS})
                              for k,d in data.items()})
    problems = {k:qpsolvers.Problem(**{s:d[s] for s in FIELDS}) for k,d in data.items()}
    warmups, repeats = (1,1) if smoke else (WARMUPS, REPEATS)
    missing = sorted(set(EXPECTED_SOLVERS) - set(qpsolvers.available_solvers))
    jobs = [(name,solver) for name in CASES for solver in EXPECTED_SOLVERS]
    rng = random.Random(64980 + run)
    count = 0
    with samples.open('x', encoding='utf-8') as stream:
        for i in range(-warmups, repeats):
            rng.shuffle(jobs)
            for series, solver in jobs:
                previous = None
                for step, name in enumerate(CASES[series]):
                    d = data[name]
                    if solver in missing:
                        row = dict(status='not_available', ms=None)
                    else:
                        batch,_ = rm.measure(problems[name], qpsolvers.solve_problem, 1,
                                             warmup=0, record_primal=True, solver=solver)
                        row = batch['attempts'][0]
                    row.update(series=series, step=step, case=name, previous=previous,
                               solver=solver, quality_pass=False, order=count,
                               phase='warmup' if i<0 else 'measurement', index=i)
                    if row['status']=='ok':
                        row.update(score(d, np.asarray(row['x']), d['reference']))
                    stream.write(json.dumps(row, allow_nan=False, separators=(',',':'))+'\n')
                    count += 1
                    previous = name
            stream.flush()
    manifest = dict(schema=1, run=run, smoke=smoke, complete=True, experiment='go2_support',
                    env=environment(), affinity=sorted(os.sched_getaffinity(0))
                    if hasattr(os, 'sched_getaffinity') else None,
                    timer='perf_counter_ns around qpsolvers.solve_problem only, cold',
                    step_order=CASES, seed=64980+run, solvers=list(EXPECTED_SOLVERS),
                    missing=missing, repeats=repeats, warmups=warmups, row_count=count,
                    feasibility_limit=FEASIBILITY, cost_limit=GAP, urdf_sha256=GO2_HASH,
                    files={p.name:digest(p) for p in [cases, samples]})
    rm.write_json_new(out/'manifest.json', manifest)
    print(f'Go2 support run {run} complete. {count} rows including warmups. Missing {missing}.')


if __name__=='__main__':
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument('--out', type=Path, required=True)
    ap.add_argument('--run', type=int, required=True)
    ap.add_argument('--smoke', action='store_true')
    args = ap.parse_args()
    if args.run < 0:
        ap.error('Run must be nonnegative')
    execute(args.out, args.run, args.smoke)
