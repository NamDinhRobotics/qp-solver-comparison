"""The immutable experiment design, not the analysis or a source of outcomes."""

import io
import hashlib
import random
from pathlib import Path

import numpy as np
from scipy import sparse as sp
import problems

SOLVERS = ('PIQP_sparse', 'PIQP_dense', 'qpmad', 'eiquadprog', 'qpOASES_mpc',
           'qpOASES_hot', 'qpSWIFT_sparse')
MODES = ('prepared', 'cached', 'rebuild', 'options', 'fixed_tail', 'changed_tail')
PHASES = ('sweep', 'ablate', 'tail-fast', 'tail-hot')
SLOTS = dict(zip(PHASES, (3, 4, 5, 1)))
FAST = ((0, 2), (0, 3), (40, 0), (40, 6), (40, 3))
SWEEP = (0, 1, 2, 3, 4, 6)
ALL = 1023
PIVOT = 1 << 7  # initialStatusBounds
BITS = ('enableRamping', 'enableFlippingBounds', 'enableRegularisation', 'enableNZCTests',
        'enableDriftCorrection', 'enableEqualities', 'terminationTolerance',
        'initialStatusBounds', 'numRegularisationSteps', 'numRefinementSteps')
SOURCE_FILES = ('__main__.py', 'design.py')
ROOT = Path(__file__).resolve().parent
REPO = ROOT.parent.parent


def require(ok, message):
    if not ok:
        raise ValueError(message)


def digest(path):
    h = hashlib.sha256()
    with open(path, 'rb') as f:
        for block in iter(lambda: f.read(1024*1024), b''):
            h.update(block)
    return h.hexdigest()


def sources():
    return {p.name: digest(p) for p in [REPO/'problems.py', *(ROOT/s for s in SOURCE_FILES)]}


def ablations():
    # Full 2 x 2 neighbourhood about both presets, pairing each other factor
    # with the initial bound status. This includes every single-factor switch.
    base = {0, ALL, PIVOT, ALL ^ PIVOT}
    for bit in range(10):
        base |= {m ^ (1 << bit) for m in (0, ALL, PIVOT, ALL ^ PIVOT)}
    require(len(base) == 40, 'option design')
    return sorted(base)


def specs(phase, run=0, slot=None, smoke=False):
    """Each record identifies an indivisible case and one explicit call order."""
    require(phase in PHASES and run >= 0, 'invalid phase or run')
    require(slot is None or slot in range(SLOTS[phase]), 'unknown slot')
    selected = [slot] if slot is not None else range(SLOTS[phase])
    cases = []
    if phase == 'sweep':
        for seed in selected:
            for n in ([10] if smoke else [*range(8, 25), 30, 40]):
                cases.append((n, seed, 0.0, seed))
                if n in (10, 14, 20, 40):
                    # Additional nonzero linearisation angles, separate from the baseline.
                    cases.append((n, seed, (-.12, .09, .15)[seed], seed))
    elif phase == 'ablate':
        masks = ablations()
        random.Random(57179 + run).shuffle(masks)
        for s in selected:
            for n in ([10] if smoke else [10, 40]):
                cases.append((n, 0, 0., s))
    elif phase == 'tail-fast':
        for s in selected:
            cases.append((FAST[s][0], 0, 0., s))
    else:
        cases.append((40, 0, 0., 0))
    random.Random(31801 + run).shuffle(cases)
    for n, seed, yaw, s in cases:
        rng = random.Random(11037 + 10000*run + 1000*int(yaw != 0) + 100*n + s)
        plan = []
        if phase == 'sweep':
            tasks = [(m, mode, ALL if m == 4 else -1) for m in SWEEP for mode in range(3)]
            warm, count = (1, 1) if smoke else (2, 5)
        elif phase == 'ablate':
            tasks = [(4, 3, mask) for mask in masks[s::4]]
            warm, count = (0, 1) if smoke else (1, 3)
        elif phase == 'tail-fast':
            tasks = [(FAST[s][1], 4, -1)]
            warm, count = (1, 4) if smoke else (3, 10000)
        else:
            tasks = [(5, 5, ALL)]
            warm, count = (1, 4) if smoke else (3, 10000)
            # Initial (unperturbed) setup is recorded separately from warmups.
            plan.append([5, 5, ALL, -warm-1])
        for i in range(-warm, count):
            for solver, mode, mask in rng.sample(tasks, len(tasks)):
                plan.append([solver, mode, mask, i])
        name = f'{phase}-slot{s}-n{n}-seed{seed}-yaw{int(yaw*100)}'
        yield dict(name=name, n=n, seed=seed, yaw=yaw, slot=s, warmup=warm,
                   measured=count), np.asarray(plan, dtype='<i4')


def dtype(n, hot):
    fields = [(k, '<i4') for k in ('method', 'mode', 'mask', 'index', 'status', 'primal_code',
                                    'iterations', 'observed_mask', 'dual_code', 'ok')]
    fields += [(k, '<i8') for k in ('total_ns', 'build_ns', 'api_ns')]
    fields += [('x', '<f8', (25*n if n else 30,))]
    if hot:
        fields += [('dual', '<f8', (36*n,))]
    return np.dtype(fields)


def inputs(n, seed, yaw):
    """For zero yaw use both original generators, without replacing their P or q."""
    if n == 0:
        raw = problems.wbc_id(seed=seed)
        return {k: (raw[k].toarray() if sp.issparse(raw[k]) else raw[k])
                for k in ('P', 'A', 'G', 'q', 'b', 'h')}
    s = problems.srbd_mpc(n, seed=seed, form='sparse')
    d = problems.srbd_mpc(n, seed=seed, form='condensed')
    Q = s['P'].diagonal()[:13]
    R = s['P'].diagonal()[-12:]
    xref = -s['q'][:13*n] / np.tile(Q, n)
    A = -s['A'][13:26, :13].toarray()
    B = -s['A'][:13, 13*n:13*n+12].toarray()
    x0 = np.linalg.solve(A, s['b'][:13])
    C = s['G'][:24, 13*n:13*n+12].toarray()
    h = s['h'][:24]
    if yaw:
        # Same nominal foot coordinates as problems.srbd_mpc, new fixed yaw.
        feet = np.array([[u,v,-.30] for u in (.19,-.19) for v in (.11,-.11)])
        A, B = problems._srbd_matrices(12., np.array([.07,.26,.24]), feet, .03, yaw=yaw)
        L = sp.diags(np.ones(n-1), -1, shape=(n,n), format='csc')
        T = sp.eye(n*13,format='csc') - sp.kron(L, A, format='csc')
        U = sp.kron(sp.eye(n), -B, format='csc')
        s['A'] = sp.hstack((T, U), format='csc')
        s['b'][:13] = A @ x0
        # Independently eliminate states via a triangular solve of the lifted
        # dynamics. C++ instead builds the impulse-response blocks directly.
        from scipy.sparse.linalg import spsolve_triangular
        free = spsolve_triangular(T, s['b'], lower=True)
        su = spsolve_triangular(T, -U.toarray(), lower=True)
        utq = su.T * np.tile(Q,n)
        P = utq @ su + np.diag(np.tile(R,n))
        d['P_dense'] = .5*(P+P.T)
        d['q'] = utq @ (free-xref)
    arrays = dict(P=d['P_dense'], A=np.zeros((0,12*n)), G=d['G_dense'],
                  q=d['q'], b=np.zeros(0), h=d['h'], lin_A=A, lin_B=B, C=C, Q=Q, R=R,
                  step_h=h, x0=x0, xref=xref, sq=s['q'], sb=s['b'], sh=s['h'])
    for name in ('P','A','G'):
        mat = s[name].tocsc(copy=True)
        mat.sort_indices()
        arrays['s'+name+'_v'] = mat.data
        arrays['s'+name+'_i'] = mat.indices
        arrays['s'+name+'_j'] = mat.indptr
        arrays['s'+name+'_shape'] = np.array(mat.shape, dtype='<i4')
    return arrays


def sparse(arrays, name):
    k = 's'+name
    return sp.csc_matrix((arrays[k+'_v'], arrays[k+'_i'], arrays[k+'_j']),
                         shape=tuple(arrays[k+'_shape']))


def sequence(q, length):
    # Exact values sent to C++ and archived. First row is init, then r=0..2
    # are warmups in full runs, then r=3..10002 are the measured hot calls.
    r = np.arange(length-1, dtype=np.float64)
    phase = .1*r[:,None] + np.arange(q.size)[None,:]
    return np.vstack([q, q * (1. + 1.e-3*np.sin(phase))])


def payload(arrays, plan, n, hot):
    """Canonical little-endian representation consumed by the native executable."""
    f = io.BytesIO()
    f.write(np.asarray([n,len(plan),int(hot)],dtype='<i4').tobytes())
    f.write(plan.tobytes())
    def put(x):
        f.write(np.asarray(x,dtype='<f8').tobytes(order='F'))
    for name in ('P','A','G','q','b','h'):
        put(arrays[name])
    if n:
        for name in ('P','A','G'):
            put(sparse(arrays,name).toarray())
        for name in ('sq','sb','sh','lin_A','lin_B','C','Q','R','step_h','x0','xref'):
            put(arrays[name])
    if hot:
        put(arrays['g'].T)
    return f.getvalue()


def check_plan(rows, plan):
    require(rows.shape == (len(plan),), 'truncated or trailing observations')
    for i, name in enumerate(('method','mode','mask','index')):
        require(np.array_equal(rows[name],plan[:,i]), 'mismatched plan '+name)
    require(np.isin(rows['ok'],[0,1]).all(),'invalid state')
    ok = rows['ok'].astype(bool)
    qpo = np.isin(rows['method'],[4,5]) & ok
    require(np.all(rows['observed_mask'][qpo]==rows['mask'][qpo]),'changed option mask')
    require(np.all(rows['status'][qpo]==0) and np.all(rows['primal_code'][qpo]==0),'qpOASES code')
    require(np.all((rows['iterations'][qpo]>=0)&(rows['iterations'][qpo]<=10000)),'nWSR')
    require(np.all(rows['total_ns'][ok]>=rows['api_ns'][ok]+rows['build_ns'][ok])
            and np.all(rows['api_ns'][ok]>=0), 'impossible timer nesting')
