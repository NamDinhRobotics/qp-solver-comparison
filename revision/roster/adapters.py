"""Five local qpsolvers adapters. Only the private recording process registers them."""
from contextlib import contextmanager

import numpy as np
from scipy import sparse as sp

from repro_config import EXPECTED_SOLVERS
from supplementary.structured_solvers import adapters as original
from .design import DENSE_PLUGINS, SPARSE_PLUGINS, KEYS, need


def ocp_blocks(p):
    """Extract exact diagonal-cost OCP stages in linear time in the stored entries."""
    P, q, G, h, A, b = (p[k] for k in KEYS)
    n, rem = divmod(len(q),25)
    nx = 13*n
    need(n and not rem and P.shape==(25*n,25*n) and A.shape==(nx,25*n)
         and G.shape==(24*n,25*n) and h.shape==(24*n,) and b.shape==(nx,),
         'unexpected SRBD dimensions')
    need(all(sp.isspmatrix_csc(m) and m.has_canonical_format for m in (P,A,G)),
         'canonical CSC inputs required')
    cost = P.diagonal()
    need(P.nnz==25*n and np.min(cost)>0., 'expected positive diagonal Hessian')
    # Equality rows contain the identity on the next state, -F on the
    # preceding state and -B on that stage's input. x0 is absorbed into b.
    e = A.tocoo(copy=False)
    identity = e.row==e.col
    previous = (e.col<nx) & ~identity
    control = e.col>=nx
    need(np.count_nonzero(identity)==nx and np.all(e.data[identity]==1.)
         and np.all(e.row[previous]//13 == e.col[previous]//13+1)
         and np.all(e.row[control]//13 == (e.col[control]-nx)//12), 'off-stage equality')
    F, B = np.zeros((n,13,13)), np.zeros((n,13,12))
    i, j = e.row[previous], e.col[previous]
    F[i//13, i%13, j%13] = -e.data[previous]
    i, j = e.row[control], e.col[control]-nx
    B[i//13, i%13, j%12] = -e.data[control]
    g = G.tocoo(copy=False)
    i, j = g.row, g.col-nx
    need(np.all((j>=0) & (i//24==j//12)), 'off-stage force inequality')
    D = np.zeros((n,24,12))
    D[i//24, i%24, j%12] = g.data
    blocks = []
    for k in range(n+1):
        item = {}
        if k:
            x = slice(13*(k-1),13*k)
            item.update(Q=np.diag(cost[x]), q=q[x])
        if k<n:
            u = slice(nx+12*k,nx+12*(k+1))
            item.update(R=np.diag(cost[u]), D=D[k], r=q[u], b=b[13*k:13*(k+1)],
                        B=B[k], ug=h[24*k:24*(k+1)], lg=np.zeros(24),
                        lg_mask=np.zeros(24), ug_mask=np.ones(24))
            if k:
                item.update(A=F[k], C=np.zeros((24,13)))
        blocks.append(item)
    return blocks


def check_blocks(p):
    """Outside the timer, check every extracted block against dense reconstruction."""
    ours = ocp_blocks(p)
    ref = original.stages(p, len(p['q'])//25)
    need(len(ours)==len(ref), 'stage count')
    for k,(a,b) in enumerate(zip(ours, ref)):
        need(set(a)==set(b) and all(np.array_equal(a[v],b[v]) for v in a),
             f'HPIPM stage {k} differs from the independent mapping')


def solve_swift(lib, p):
    # The C API borrows the CSC arrays. Keep the private 64-bit index and
    # double buffers alive through copy_solution, which releases the handle.
    arrays = []
    for key in ('P','A','G'):
        a = p[key]
        need(sp.isspmatrix_csc(a) and a.has_canonical_format, 'canonical CSC required')
        arrays.extend((a.indptr.astype(np.int64), a.indices.astype(np.int64),
                       a.data.astype(np.float64)))
    arrays.extend(np.array(p[k],dtype=np.float64,copy=True,order='C') for k in ('q','h','b'))
    args = [len(p['q']), len(p['h']), len(p['b'])] + [a.ctypes.data for a in arrays]
    solve, read = original.swift_setup(lib, args)
    return read(solve())


def plugin(name, dense_solve, swift_lib, Solution):
    def solve(problem, initvals=None, verbose=False):
        need(initvals is None and not verbose, 'only fresh silent calls are supported')
        P, q, G, h, A, b, lb, ub = problem.unpack()
        need(lb is None and ub is None, 'unexpected variable bounds')
        if name in DENSE_PLUGINS:
            need(A is None and b is None and not sp.issparse(P)
                 and not sp.issparse(G), 'expected a condensed ndarray QP')
            engine = 'qpOASES' if name=='qpoases_mpc' else name
            x, ok, status, iterations = dense_solve(engine,P,q,G,h)
        else:
            p = dict(zip(KEYS,(P,q,G,h,A,b)))
            if name=='hpipm_balance':
                solve_qp, read = original.hp_stage(ocp_blocks(p), 'balance')
                ok, status, iterations, x = read(solve_qp())
            else:
                need(name=='qpswift', 'unexpected plugin')
                ok, status, iterations, x = solve_swift(swift_lib, p)
        sol = Solution(problem)
        sol.found, sol.x = bool(ok), x
        sol.extras = dict(status=str(status), iterations=iterations)
        return sol
    return solve


@contextmanager
def registered(dense_solve, swift_lib):
    """Restore the exact original registry even on an exception."""
    from qpsolvers import Problem, Solution, solve_problem
    from qpsolvers.solvers import solve_function, available_solvers, dense_solvers, sparse_solvers

    methods = solve_function.copy()
    lists = (available_solvers, dense_solvers, sparse_solvers)
    original_lists = tuple(lst.copy() for lst in lists)
    # Some hpipm_python versions also enable qpsolvers' optional dense-only
    # hpipm wrapper. Leave it untouched. Only our OCP path is scheduled.
    need(set(methods)==set(available_solvers) and
         set(methods)-{'hpipm'}==set(EXPECTED_SOLVERS), 'unexpected built-in roster')
    try:
        for name in DENSE_PLUGINS + SPARSE_PLUGINS:
            need(name not in methods, 'would replace a packaged solver')
            solve_function[name] = plugin(name, dense_solve, swift_lib, Solution)
            available_solvers.append(name)
            (dense_solvers if name in DENSE_PLUGINS else sparse_solvers).append(name)
        need(len(solve_function)==len(methods)+5, 'incorrect registered roster')
        yield Problem, solve_problem
        need(all(solve_function[k] is f for k,f in methods.items()), 'changed built-in dispatch')
    finally:
        solve_function.clear()
        solve_function.update(methods)
        for target,old in zip(lists,original_lists):
            target[:] = old
