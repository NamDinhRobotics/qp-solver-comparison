"""Non-timing CPU model of the warp's reduction order and QR prefix reuse."""
import argparse
import json
from pathlib import Path

import numpy as np

from revision.cuda import audit as frozen
from revision.cuda.__main__ import NAMES, sha
from .generate import generated, require


def tree(a):
    """Lane 0 after XOR strides 8, 4, 2, 1. Lanes 12 through 15 are zero."""
    x = a[..., :8].copy()
    x[..., :4] += a[..., 8:12]
    y = x[..., :4] + x[..., 4:]
    z = y[..., :2] + y[..., 2:]
    return z[..., 0] + z[..., 1]


def project(B, d, active, begin, Q, R, coords):
    """Recompute an arbitrary changed suffix on inputs sharing these pivots."""
    k = len(active)
    Q, R, coords = Q.copy(), R.copy(), coords.copy()
    for j in range(begin, k):
        q = B[active[j]].copy()
        R[j] = 0.
        for _ in range(2):
            for i in range(j):
                weight = tree(q*Q[i])
                R[j, i] += weight
                q -= weight*Q[i]
        length = np.sqrt(tree(q*q))
        require(length > 1.e-12, 'singular working set in CPU model')
        coords[:, j] = (d[:, active[j]] - tree(coords*R[j]))/length
        R[j, j] = length
        Q[j] = q/length
    u = np.zeros_like(coords)
    for j in range(k):
        u += coords[:, j, None]*Q[j]
    dual = -coords[:, :k].copy()
    for j in range(k-1, -1, -1):
        dual[:, j] /= R[j, j]
        dual[:, :j] -= dual[:, j, None]*R[j, :j]
    return Q, R, coords, u, dual


def solve(d):
    """Group identical incoming pivot choices to avoid repeating QR in Python.

    Each right-hand side independently selects its next row. The actual GPU
    kernel does not share state across requests, even for identical pivots.
    """
    qs, B = d['qs'], d['B']
    count = len(qs)
    base = qs @ d['M'].T + d['offset']
    rhs = d['h'] - base @ d['G'].T
    x, rounds = np.empty_like(base), np.zeros(count, dtype=int)
    coords = np.zeros((count, 12))
    pending = [(np.arange(count), (), np.zeros((12, 12)), np.zeros((12, 12)),
                coords, np.zeros_like(coords), np.empty((count, 0)), 1)]
    additions, removals = 0, 0
    while pending:
        ids, active, Q, R, coords, u, dual, step = pending.pop()
        v = u @ B.T - rhs[ids]
        choice = np.where(v.max(axis=1) > 1.e-9, v.argmax(axis=1)+1, 0)
        if active:
            choice = np.where(dual.min(axis=1) < -1.e-9, -dual.argmin(axis=1)-1, choice)
        for pivot in np.unique(choice):
            mask = choice == pivot
            take = ids[mask]
            if pivot == 0:
                x[take] = base[take] + u[mask] @ d['E'].T
                rounds[take] = step
                continue
            require(step < 80, 'iteration cap in CPU model')
            if pivot > 0:
                require(len(active) < 12, 'too many rows in CPU model')
                additions += len(take)
                begin = len(active)
                changed = active + (int(pivot-1),)
            else:
                removals += len(take)
                begin = int(-pivot-1)
                changed = active[:begin] + active[begin+1:]
            updated = project(B, rhs[take], changed, begin, Q, R, coords[mask])
            pending.append((take, changed, *updated, step+1))
    require(np.all(rounds > 0), 'incomplete CPU model')
    return x, rounds, additions, removals


def check(folder):
    generated()
    design = json.loads((folder/'design.json').read_text())
    receipt = json.loads((folder/'receipt.json').read_text())
    require(receipt['design.json'] == sha(folder/'design.json'), 'different metadata')
    count = design['count'] + design['warm']
    for name in NAMES:
        for ext in ('.raw', '.npz'):
            require(receipt[name+ext] == sha(folder/(name+ext)), 'different raw input')
        with np.load(folder/(name+'.npz'), allow_pickle=False) as f:
            d = dict(f)
        x, rounds, add, drop = solve(d)
        records = np.fromfile(folder/(name+'.raw'), dtype=frozen.SINGLE, count=6*count)
        host = records[records['method'] == 0]
        require(np.array_equal(host['i'], np.arange(count)-design['warm']), 'host row order')
        err = float(np.max(np.abs(host['x']-x)))
        kkt = float(frozen.kkt(d, d['qs'], x).max())
        diff = int(np.sum(host['rounds'] != rounds))
        print(name, 'requests', count, 'adds', add, 'drops', drop,
              'round mismatches', diff, 'max difference', err, 'KKT max', kkt)
        require(np.all(host['code'] == 0) and err <= 1.e-7 and kkt <= 1.e-6,
                'CPU model failed numerical check')


if __name__ == '__main__':
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('folder', type=Path)
    check(p.parse_args().folder)
