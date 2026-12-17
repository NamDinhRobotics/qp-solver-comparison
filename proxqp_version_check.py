"""Re-check ProxQP with observed, not assumed, defaults.

A returned status is not independently verified by its name. Finite diagnostics
are recorded even for failure; they are never relabelled as successful solves.
"""
import argparse
import importlib.metadata as md
import json
import platform
from pathlib import Path

import numpy as np
import problems as pb
import proxsuite
from repro_measurement import metrics


def settings_snapshot(settings):
    values = {}
    for name in sorted(dir(settings)):
        if name.startswith('_'):
            continue
        value = getattr(settings, name)
        if isinstance(value, (bool, int, str)) or value is None:
            values[name] = value
        elif isinstance(value, float) and np.isfinite(value):
            values[name] = value
        elif not callable(value):
            values[name] = str(value)
    return values


def probe(horizons):
    out = {'version': md.version('proxsuite'), 'platform': platform.platform(),
           'python': platform.python_version(), 'numpy': md.version('numpy'),
           'kind': 'new_measurement', 'rows': []}
    for N in horizons:
        d = pb.srbd_mpc(horizon=N, form='condensed', seed=0)
        P, q, G, h = (d[k] for k in ('P_dense', 'q', 'G_dense', 'h'))
        for mode, threshold in (('true_defaults', None), ('eps_pinf_1e-6', 1e-6)):
            qp = proxsuite.proxqp.dense.QP(len(q), 0, len(h))
            before = settings_snapshot(qp.settings)
            qp.settings.verbose = False
            if threshold is not None:
                qp.settings.eps_primal_inf = threshold
            qp.init(P, q, None, None, G, None, h)
            configured = settings_snapshot(qp.settings)
            qp.solve()
            status = str(qp.results.info.status).split('.')[-1]
            row = dict(N=N, mode=mode, status=status, iter=int(qp.results.info.iter),
                       default_settings=before, effective_settings=configured,
                       solver_reported_success=status == 'PROXQP_SOLVED')
            try:
                quality = metrics(P, q, G, h, None, None, qp.results.x)
                row.update(obj=quality['objective'],
                           viol=float(np.max(G @ qp.results.x - h)),
                           rel_ineq_violation=quality['rel_ineq_violation'],
                           finite_primal=True)
            except (ValueError, TypeError) as exc:
                row.update(obj=None, viol=None, rel_ineq_violation=None,
                           finite_primal=False, diagnostic_error=str(exc))
            out['rows'].append(row)
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('out', type=Path)
    ap.add_argument('--horizons', default='10,20,30,40')
    args = ap.parse_args()
    try:
        horizons = [int(v) for v in args.horizons.split(',')]
        if not horizons or min(horizons) < 1 or len(set(horizons)) != len(horizons):
            raise ValueError
    except ValueError:
        ap.error('horizons must be distinct positive integers')
    if args.out.exists():
        raise FileExistsError(args.out)
    result = probe(horizons)
    with args.out.open('x') as f:
        json.dump(result, f, indent=2, allow_nan=False)
        f.write('\n')
    for row in result['rows']:
        print(row['N'], row['mode'], row['status'], row['iter'], row['obj'])


if __name__ == '__main__':
    main()
