"""Fresh solver instances, unmodified preset tolerances and a common primal order."""
import ctypes as ct
from hashlib import sha256
import os
from pathlib import Path
import subprocess

import numpy as np

SOURCE = Path(__file__).resolve().parent
SWIFT_REF = '24608b671d0e7ecde4d14ee8530d1656d6940fd1'
SOLVERS = ('hpipm_balance', 'hpipm_speed_abs', 'hpipm_speed_abs_iter100', 'qpswift', 'piqp')


def native_build(out):
    import hpipm_python
    import piqp
    # Compile the pinned sparse C entry point, not qpSWIFT's dense Python binding.
    if not os.getenv('QPSWIFT_SRC'):
        raise ValueError('Set QPSWIFT_SRC to the pinned upstream source checkout')
    src = Path(os.environ['QPSWIFT_SRC']).resolve()
    git = ['git', '-C', str(src)]
    if subprocess.check_output(git + ['rev-parse','HEAD'], text=True).strip() != SWIFT_REF:
        raise ValueError('qpSWIFT commit mismatch')
    if subprocess.check_output(git + ['status','--porcelain','--','src','include']):
        raise ValueError('Modified qpSWIFT C sources or headers')
    target = out/'swift.so'
    cc = os.getenv('CC', 'cc')
    flags = ['-O3','-std=gnu11','-fPIC','-shared']
    subprocess.run([cc, *flags, '-I', str(src/'include'), str(SOURCE/'swift.c'),
                    *map(str,sorted((src/'src').glob('*.c'))), '-lm', '-o', str(target)], check=True)
    lib = ct.CDLL(str(target))
    lib.new_problem.argtypes = [ct.c_long]*3 + [ct.c_void_p]*12
    lib.new_problem.restype = ct.c_void_p
    lib.solve_problem.argtypes = [ct.c_void_p]
    lib.solve_problem.restype = ct.c_long
    lib.copy_solution.argtypes = [ct.c_void_p]*2
    lib.copy_solution.restype = ct.c_long
    ct.CDLL('libhpipm.so')
    binaries = {target, Path(piqp.__file__)}
    for line in Path('/proc/self/maps').read_text().splitlines():
        if '/' in line and Path(line.split()[-1]).name.startswith(('libhpipm.so','libblasfeo.so')):
            binaries.add(Path(line.split()[-1]))
    return lib, dict(qpswift=SWIFT_REF, flags=flags, cc=subprocess.check_output(
        [cc,'--version'], text=True).splitlines()[0], sha256={p.name:sha256(p.read_bytes()).hexdigest()
        for p in sorted(binaries)}, hpipm_wrapper=sha256(Path(hpipm_python.__file__).read_bytes()).hexdigest())


def stages(p, n):
    """Extract exact OCP blocks with initial state absorbed into b[0]."""
    P, A, G = (p[k].toarray() for k in ('P','A','G'))
    P2, A2, G2 = (np.zeros_like(v) for v in (P,A,G))
    q, b, h = (p[k] for k in ('q','b','h'))
    if n<1 or P.shape!=(25*n,25*n) or A.shape!=(13*n,25*n) or G.shape!=(24*n,25*n):
        raise ValueError('Not an SRBD sparse layout')
    blocks = []
    for k in range(n+1):
        row = {}
        state = slice(13*(k-1),13*k)
        if k:
            row['Q'] = P2[state,state] = P[state,state]
            row['q'] = q[state]
        if k<n:
            control = slice(13*n+12*k,13*n+12*(k+1))
            dyn = slice(13*k,13*(k+1))
            bound = slice(24*k,24*(k+1))
            row['R'] = P2[control,control] = P[control,control]
            row['D'] = G2[bound,control] = G[bound,control]
            row.update(r=q[control], b=b[dyn], B=-A[dyn,control], ug=h[bound],
                       lg=np.zeros(24), lg_mask=np.zeros(24), ug_mask=np.ones(24))
            A2[dyn,control] = -row['B']
            A2[dyn,dyn] = np.eye(13)
            if k:
                row.update(A=-A[dyn,state], C=np.zeros((24,13)))
                A2[dyn,state] = -row['A']
        blocks.append(row)
    if not all(np.array_equal(a,b) for a,b in ((P,P2),(A,A2),(G,G2))):
        raise ValueError('Stage mapping lost a matrix term')
    return blocks


def hp_stage(blocks, mode):
    import hpipm_python as hp
    n = len(blocks)-1
    dim = hp.hpipm_ocp_qp_dim(n)
    for k in range(n+1):
        dim.set('nx', 13 if k else 0, k)
        dim.set('nu', 12 if k<n else 0, k)
        dim.set('ng', 24 if k<n else 0, k)
    qp = hp.hpipm_ocp_qp(dim)
    for k, block in enumerate(blocks):
        for key,value in block.items():
            qp.set(key, value, k)
    sol = hp.hpipm_ocp_qp_sol(dim)
    arg = hp.hpipm_ocp_qp_solver_arg(dim, mode.removesuffix('_iter100'))
    arg.set('warm_start', 0)
    if mode.endswith('_iter100'):
        arg.set('iter_max', 100)
    solver = hp.hpipm_ocp_qp_solver(dim,arg)

    def read(_):
        x = np.concatenate([sol.get('x',k).ravel() for k in range(1,n+1)] +
                           [sol.get('u',k).ravel() for k in range(n)])
        status = int(solver.get('status'))
        return status==0, str(status), int(solver.get('iter')), x
    return lambda: solver.solve(qp,sol), read


def hp_dense(p, mode):
    import hpipm_python as hp
    dim = hp.hpipm_dense_qp_dim()
    dim.set('nv', len(p['q']))
    dim.set('ne', len(p['b']))
    dim.set('ng', len(p['h']))
    dim.set('nb', 0)
    qp = hp.hpipm_dense_qp(dim)
    for field, key in [('H','P_dense'),('g','q'),('A','A_dense'),('b','b'),('C','G_dense'),('ug','h')]:
        qp.set(field,p[key])
    qp.set('lg',np.zeros_like(p['h']))
    qp.set('lg_mask',np.zeros_like(p['h']))
    sol = hp.hpipm_dense_qp_sol(dim)
    arg = hp.hpipm_dense_qp_solver_arg(dim, mode.removesuffix('_iter100'))
    arg.set('warm_start', 0)
    if mode.endswith('_iter100'):
        arg.set('iter_max', 100)
    solver = hp.hpipm_dense_qp_solver(dim,arg)

    def read(_):
        status = int(solver.get('status'))
        return status==0, str(status), int(solver.get('iter')), sol.get('v').ravel().copy()
    return lambda: solver.solve(qp,sol), read


def swift_setup(lib, args):
    handle = lib.new_problem(*args)
    if not handle:
        raise RuntimeError('QP_SETUP failed')

    def read(status):
        x = np.empty(args[0])
        it = int(lib.copy_solution(handle,x.ctypes.data))
        return status==0, str(status), it, x
    return lambda: lib.solve_problem(handle), read


def piqp_setup(p, n):
    import piqp
    solver = piqp.SparseSolver() if n else piqp.DenseSolver()
    suffix = '' if n else '_dense'
    solver.setup(p['P'+suffix],p['q'],p['A'+suffix],p['b'],p['G'+suffix],None,p['h'])

    def read(status):
        r = solver.result
        return status==piqp.Status.PIQP_SOLVED, str(status), int(r.info.iter), r.x.ravel().copy()
    return solver.solve, read


def factories(p, n, lib):
    blocks = stages(p,n) if n else None
    # Build native CSC index arrays once. Capture them to keep the pointers alive.
    arrays = []
    for name in ('P','A','G'):
        a = p[name].copy()
        a.sort_indices()
        arrays.extend([a.indptr.astype(np.int64),a.indices.astype(np.int64),a.data.copy()])
    arrays.extend([p[k].copy() for k in ('q','h','b')])
    args = [len(p['q']), len(p['h']), len(p['b'])] + [a.ctypes.data for a in arrays]
    return {'hpipm_'+mode: (lambda mode=mode: hp_stage(blocks,mode) if n else hp_dense(p,mode))
            for mode in ('balance','speed_abs','speed_abs_iter100')} | {
        'qpswift':lambda buffers=arrays: swift_setup(lib,args), 'piqp':lambda: piqp_setup(p,n)}
