"""Fixed recovery design. This file is also used by the solver-free audit."""
from itertools import product
from pathlib import Path
from random import Random

from revision.dynamic.audit import checksum
from revision.dynamic.scoring import OBJECTIVE_GATE, PRIMAL_GATE
from revision.dynamic.sequence import NSTEP, REF_TOL

ROOT = Path(__file__).resolve().parents[2]
HORIZONS = (10, 20, 30, 40)
SCENARIOS = ('stress', 'trot')
ARMS = tuple(product(('condensed', 'sparse'), ('reset', 'warm')))
FRESH = 'EQUALITY_CONSTRAINED_INITIAL_GUESS'
RETAIN = 'WARM_START_WITH_PREVIOUS_RESULT'
SOLVED = 'PROXQP_SOLVED'
PROX = dict(verbose=False, eps_abs=1.e-8, eps_rel=0., eps_primal_inf=1.e-9,
            max_iter=100, max_iter_in=300)
CONFIG = dict(proxqp=PROX, max_retries=1, primal=PRIMAL_GATE, offline=OBJECTIVE_GATE,
              reference_kkt=REF_TOL, steps=NSTEP, deadline_ns=30_000_000,
              policy='fresh retry on status, invalid vector or primal violation')
DYNAMIC = ('revision/dynamic/sequence.py', 'revision/dynamic/scoring.py',
           'revision/dynamic/adapters.py', 'problems.py', 'warmstart_controlled.py')


def sources():
    files = (*DYNAMIC, 'supplementary/common.py', 'revision/recovery/__main__.py',
             'revision/recovery/protocol.py', 'revision/recovery/record.py')
    return {s: checksum(ROOT / s) for s in files}


def schedule(seed, horizons):
    order = list(product(SCENARIOS, HORIZONS))
    Random(923167 + seed).shuffle(order)
    return [(name, n) for name, n in order if n in horizons]


def arm_order(seed, scenario, n):
    order = list(ARMS)
    Random(65447 + seed*1000 + 10*n + SCENARIOS.index(scenario)).shuffle(order)
    return order


def case_name(seed, scenario, n):
    return f'{scenario}-{n}-{seed}'
