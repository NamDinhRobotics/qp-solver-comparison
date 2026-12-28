"""Dense-only ABI for a fresh qpmad, eiquadprog or qpOASES MPC invocation."""
import ctypes as ct
from hashlib import sha256
import json
import os
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[2]
SOURCES = ('revision/roster/bridge.cpp', 'revision/roster/bridge.py', 'revision/roster/build.sh',
           'revision/native/interface.hpp', 'revision/native/hot.hpp', 'revision/native/solvers.cpp',
           'reproducibility/native-refs.sh')
METHODS = {'qpmad': 2, 'eiquadprog': 3, 'qpOASES': 4}
ALIASES = {'qpoases': 'qpOASES', 'qpoases_mpc': 'qpOASES', 'qpOASES_mpc': 'qpOASES'}
SUCCESS = {'qpmad': 'qpmad:code=0', 'eiquadprog': 'eiquadprog:code=0',
           'qpOASES': 'qpOASES:init=0,primal=0,mask=1023'}
SUCCESS.update({k: SUCCESS[v] for k,v in ALIASES.items()})
SETTINGS = {
    'qpmad': dict(solver='qpmad::Solver', preset='defaults', fresh=True),
    'eiquadprog': dict(solver='EiquadprogFast', preset='defaults', fresh=True),
    'qpOASES': dict(solver='QProblem', preset='setToMPC', mask=1023, nWSR=10000,
                    printLevel='PL_NONE', fresh=True),
}
_LIB = _LOADED = None


def digest(path):
    return sha256(path.read_bytes()).hexdigest()


def sources():
    return {name: digest(ROOT/name) for name in SOURCES}


def pins():
    assignments = dict(l[7:].split('=', 1) for l in (ROOT/SOURCES[-1]).read_text().splitlines()
                       if l.startswith('export '))
    return {k: assignments[k.upper().replace('-', '_') + '_REF']
            for k in ('eigen','qpmad','qpOASES','eiquadprog','jrl-cmakemodules')}


def verify(meta, binary):
    """Reject an incompatible local build before entering the dynamic loader."""
    if (meta['schema'] != 1 or meta['abi'] != 1 or meta['library'] != binary.name or
            meta['binary'] != digest(binary) or meta['sources'] != sources() or
            meta['versions'] != pins() or meta['settings'] != SETTINGS):
        raise ValueError('roster binary, source, ABI, settings or pinned dependency mismatch')
    options = meta['options']
    if ([x['bit'] for x in options] != list(range(10)) or
            len({x['option'] for x in options}) != 10 or
            any(x['default'] == x['mpc'] for x in options)):
        raise ValueError('invalid qpOASES preset')
    if meta['archive_mode'] not in ('pinned-shared-link', 'private-pic-rebuild'):
        raise ValueError('unrecognized static archive provenance')


def prepare():
    """Bind once, before clocks start. Return the path-free build record."""
    global _LIB, _LOADED
    configured = os.environ.get('RICO_ROSTER_LIB')
    if not configured:
        raise RuntimeError('set RICO_ROSTER_LIB to the new libroster.so')
    path = Path(configured).resolve(strict=True)
    manifest = (path.parent/'build.json').read_bytes()
    meta = json.loads(manifest)
    verify(meta, path)
    meta['manifest_sha256'] = sha256(manifest).hexdigest()
    token = (path, meta['manifest_sha256'])
    if _LIB is None:
        lib = ct.CDLL(str(path), mode=ct.RTLD_LOCAL)
        lib.rico_roster_abi.argtypes = []
        lib.rico_roster_abi.restype = ct.c_int
        if lib.rico_roster_abi() != 1:
            raise RuntimeError('incompatible roster ABI')
        lib.rico_roster_solve.argtypes = ([ct.c_int]*3 + [ct.c_void_p]*5 +
            [ct.POINTER(ct.c_int), ct.POINTER(ct.c_char), ct.c_size_t])
        lib.rico_roster_solve.restype = ct.c_int
        _LIB, _LOADED = lib, token
    elif token != _LOADED:
        raise RuntimeError('use a fresh Python process for a different shared object')
    return meta


def _dense(value):
    x = np.asarray(value)
    if x.dtype.kind not in 'fiu':
        raise TypeError('dense real matrices and vectors required')
    return np.require(x, dtype=np.float64, requirements=('C','A'))


def solve(name, P, q, G, h):
    """Solve 0.5 x' P x + q' x subject to Gx <= h. No external array is modified."""
    if _LIB is None:
        raise RuntimeError('call bridge.prepare() before starting the replay')
    key = ALIASES.get(name, name)
    if key not in METHODS:
        raise ValueError('unsupported roster plugin')
    P, q, G, h = map(_dense, (P, q, G, h))
    n, m = q.size, h.size
    if (not (0 < n < 2**31 and 0 < m < 2**31) or q.shape != (n,) or h.shape != (m,)
            or P.shape != (n, n) or G.shape != (m, n)):
        raise ValueError('expected P(n,n), q(n), G(m,n), h(m) with positive dimensions')
    x = np.empty(n, dtype=np.float64)
    result = (ct.c_int*4)()
    error = ct.create_string_buffer(512)
    rc = _LIB.rico_roster_solve(METHODS[key], n, m, P.ctypes.data, q.ctypes.data,
                                G.ctypes.data, h.ctypes.data, x.ctypes.data,
                                result, error, len(error))
    code, primal, iterations, mask = result
    status = (f'qpOASES:init={code},primal={primal},mask={mask}' if key == 'qpOASES'
              else f'{key}:code={code}')
    if rc not in (0, 1):
        status += f',bridge={rc},error=' + error.value.decode('utf-8', errors='replace')
    elif (rc == 0) != (status == SUCCESS[key]):
        raise RuntimeError('inconsistent solver return and bridge status')
    ok = rc == 0
    return x if ok else None, ok, status, iterations if iterations >= 0 else None
