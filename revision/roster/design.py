"""Canonical inputs and randomization, independent of wrapper availability."""
import hashlib
from pathlib import Path
import random

import numpy as np
from scipy import sparse as sp

import problems
from repro_config import EXPECTED_SOLVERS

HORIZONS = (*range(8, 25), 30, 40)
CHECK_HORIZONS = (10, 40)
FORMS = ('condensed', 'sparse')
KEYS = ('P','q','G','h','A','b')
DENSE_PLUGINS = ('qpmad', 'eiquadprog', 'qpoases_mpc')
SPARSE_PLUGINS = ('hpipm_balance', 'qpswift')
PATHS = tuple((form, name) for form, plugins in zip(FORMS, (DENSE_PLUGINS, SPARSE_PLUGINS))
              for name in (*EXPECTED_SOLVERS, *plugins))
WARMUP, REPEATS = 2, 5
ORDER_SEED = 74191
MIN_REST_NS = 2_000_000
ROOT = Path(__file__).resolve().parent
REPO = ROOT.parents[1]


def need(condition, message):
    if not condition:
        raise ValueError(message)


def schedule(run, check_only=False):
    """Shuffle case blocks, then independently permute all paths in each round."""
    need(run in (0,1,2), 'trajectory seed must be 0, 1 or 2')
    rng = random.Random(ORDER_SEED+run)
    cases = list(CHECK_HORIZONS if check_only else HORIZONS)
    rng.shuffle(cases)
    repeats = (0,) if check_only else range(-WARMUP, REPEATS)
    return [(N,i,form,name) for N in cases for i in repeats
            for form,name in rng.sample(PATHS, len(PATHS))]


def problem(N, seed, form):
    """Dense reduced coordinates or CSC explicit-state coordinates."""
    need(form in FORMS and N in HORIZONS and seed in (0,1,2), 'invalid case')
    base = problems.srbd_mpc(horizon=N, form=form, seed=seed)
    p = {}
    for key in KEYS:
        value = base[key+'_dense'] if form=='condensed' and key in ('P','G') else base[key]
        if value is None:
            p[key] = None
        elif sp.issparse(value):
            a = value.tocsc(copy=True)
            a.sum_duplicates()
            a.eliminate_zeros()
            a.sort_indices()
            for buf in (a.data, a.indices, a.indptr):
                buf.flags.writeable = False
            p[key] = a
        else:
            a = np.ascontiguousarray(value, dtype=np.float64)
            a.flags.writeable = False
            p[key] = a
    return p


def dense(a):
    return np.ascontiguousarray(a.toarray() if sp.issparse(a) else a, dtype='<f8')


def fingerprint(p):
    """Hash named dense values. Missing equality arrays and None are equivalent."""
    digest = hashlib.sha256()
    for key in KEYS:
        if p.get(key) is None:
            digest.update((key+'=None').encode('ascii'))
        else:
            a = dense(p[key])
            digest.update(str((key,a.shape)).encode('ascii'))
            digest.update(memoryview(a).cast('B'))
    return digest.hexdigest()


def sha(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def sources():
    paths = ['problems.py', 'repro_config.py', 'supplementary/common.py',
             'supplementary/structured_solvers/adapters.py',
             'supplementary/structured_solvers/swift.c']
    paths += ['revision/roster/'+name for name in
              ('__init__.py','__main__.py','design.py','record.py','adapters.py',
               'bridge.py','bridge.cpp','build.sh','structured.sh')]
    return {name: sha(REPO/name) for name in paths}
