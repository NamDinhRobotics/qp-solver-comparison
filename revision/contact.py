"""Offline friction-model sensitivity on every stored loaded Go2 snapshot.

Run python -B -m revision.contact --stress-data STRESS_DATA --out NEW.json.
Only the tangential contact set changes. No benchmark times are collected.
"""
import argparse
import hashlib
import json
import math
from pathlib import Path

import numpy as np

from .audit_qps import KEYS, kkt_reference, put_json


MU = 0.6
SIDES = (4, 8, 16, 32, 64)
FEET = ('FL', 'FR', 'RL', 'RR')
JOINTS = [foot+'_'+joint for foot in FEET for joint in ('hip', 'thigh', 'calf')]
NAMES = tuple(f'{pose}_{support}_push' for pose in ('nominal', 'tall') for support in ('0123', '012'))
AXES = np.array([[1.,0.], [-1.,0.], [0.,1.], [0.,-1.]])
TOL = 1e-8


def require(ok, message):
    if not ok:
        raise ValueError(message)


def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def norm(x):
    return float(np.max(np.abs(x), initial=0.))


def mv(a, x):
    return np.einsum('ij,j->i', a, x, optimize=False)


def _rebuild(d, directions, slope):
    """One block per foot, then the original signed torque rows."""
    count, sides, _ = directions.shape
    g = np.zeros((count*(sides+2), len(d['q'])))
    for i, normals in enumerate(directions):
        j = 18 + 3*i
        rows = g[i*(sides+2):(i+1)*(sides+2), j:j+3]
        rows[:sides, :2] = normals
        rows[:sides, 2] = -slope
        rows[sides:, 2] = (1., -1.)
    h = np.tile(np.r_[np.zeros(sides), 250., -5.], count)
    return dict(P=d['P'].copy(), q=d['q'].copy(), A=d['A'].copy(), b=d['b'].copy(),
                G=np.vstack((g, d['G'][-24:])), h=np.r_[h, d['h'][-24:]])


def _feet(d):
    n = len(d['q'])
    require(n in (27,30), 'expected the three- or four-contact Go2 input')
    k = (n-18)//3
    original = _rebuild(d, np.tile(AXES, (k,1,1)), MU)
    require(all(np.array_equal(d[key], original[key]) for key in ('G','h')),
            'expected the original square outer approximation and normal bounds')
    require(np.array_equal(d['G'][-24:-12], -d['G'][-12:]), 'signed torque rows')
    return k


def inner_polygon(d, sides=16):
    """Return six dense arrays for a regular inscribed polygon, without mutation.

    The square has axis-aligned faces. Finer polygons have vertices at
    2*j*pi/sides, including the four diagonal vertices of the inner square.
    Thus every successive polygon contains the previous one. Friction rows
    precede the upper and lower normal bounds of each foot.
    """
    k = _feet(d)
    require(sides in SIDES, 'use the fixed nested series of regular polygons')
    theta = (2*np.arange(sides)+1)*np.pi/sides
    normals = AXES if sides==4 else np.column_stack((np.cos(theta),np.sin(theta)))
    return _rebuild(d, np.tile(normals, (k,1,1)), MU*math.cos(math.pi/sides))


def _checked(d, x, y, z):
    """Recalculate KKT and the dual lower bound by explicit summation."""
    p,q,g,h,a,b = (d[key] for key in KEYS)
    x,y,z = (np.asarray(v,dtype=float) for v in (x,y,z))
    require(all(v.shape==rhs.shape and np.isfinite(v).all()
                for v,rhs in ((x,q),(y,b),(z,h))), 'invalid primal or dual vector')
    diag = p.diagonal()
    require(np.array_equal(np.diag(diag),p) and min(diag)>0, 'positive diagonal Hessian')
    v = mv(g,x)-h
    err = dict(eq=norm(mv(a,x)-b), ineq=norm(v.clip(min=0)),
               stationarity=norm(diag*x+q+mv(a.T,y)+mv(g.T,z)),
               complementarity=norm(v*z), dual_sign=norm(z.clip(max=0)))
    require(all(math.isfinite(t) and t<=TOL for t in err.values()), 'failed KKT check')
    ids = np.flatnonzero(np.abs(v)<=1e-7)
    require(np.array_equal(ids,np.flatnonzero(z>1e-8)), 'ambiguous binding row or multiplier')
    cost = math.fsum(x*(.5*diag*x+q))
    zz = np.maximum(z,0.)
    linear = q+mv(a.T,y)+mv(g.T,zz)
    dual = -.5*math.fsum(linear**2/diag)-math.fsum(b*y)-math.fsum(h*zz)
    require(abs(cost-dual)<=1e-7, 'failed primal-dual objective check')
    return dict(x=x.tolist(), y=y.tolist(), z=z.tolist(), residuals=err,
                active=ids.tolist(), min_multiplier=float(min(z[ids])) if len(ids) else None,
                f=cost, constant=.5*math.fsum(q**2/diag), dual_lower=dual, gap=cost-dual)


def verified_reference(d, rest_x=None):
    """Return a checked active-set reference for an offline loaded QP.

    A stored rest vector only seeds a feasible active-set search. If absent
    or infeasible, compute the zero-target rest solution on the new rows.
    The return value also works with revision.audit_qps.assessment.
    """
    x = np.asarray(rest_x,dtype=float) if rest_x is not None else None
    if (x is None or x.shape!=d['q'].shape or not np.isfinite(x).all() or
            norm(mv(d['A'],x)-d['b'])>1e-9 or max(mv(d['G'],x)-d['h'])>1e-9):
        rest = dict(d, q=np.zeros_like(d['q']))
        x = np.asarray(kkt_reference(rest)['x'])
    active = np.flatnonzero(np.abs(mv(d['G'],x)-d['h'])<=1e-9).tolist()
    result = kkt_reference(d, dict(x=x,active=active))
    witness = _checked(d, result['x'], result['y'], result['z'])
    require(witness['active']==result['active'], 'reference active-set mismatch')
    return witness


def _tangent(d, x):
    f = x[18:].reshape(-1,3)[:,:2]
    rho = np.hypot(f[:,0],f[:,1])
    require(min(rho)>1e-10, 'zero tangential force in a circular Newton step')
    normals = f/rho[:,None]
    return _rebuild(d, normals[:,None,:], MU), normals, rho


def circular_reference(d, seed):
    """Active circular KKT equations, started from the finest inner polygon.

    Each foot has one nonlinear row ||f_xy|| - mu*f_z. Its gradient defines
    an outer supporting halfspace for the cone. A feasible point attaining
    the dual bound for these halfspaces is also optimal for the circular set.
    """
    k = _feet(d)
    s = SIDES[-1]
    x = np.array(seed['x'])
    z = np.array(seed['z'])
    old = z[:-24].reshape(k,s+2)
    # Merge the multipliers at each vertex for initialization only.
    initial = np.column_stack((old[:,:s].sum(axis=1), old[:,s:])).ravel()
    z = np.r_[initial, z[-24:]]
    active = np.flatnonzero(z>0)
    p,q,a,b = (d[key] for key in ('P','q','A','b'))
    n = len(x)
    lag = np.r_[seed['y'],z[active]]
    for _ in range(16):
        for _ in range(25):
            linear, directions, rho = _tangent(d,x)
            g,h = linear['G'],linear['h']
            z.fill(0.)
            z[active] = lag[len(b):]
            H = p.copy()
            for j, unit in enumerate(directions):
                xy = slice(18+3*j,20+3*j)
                H[xy,xy] += z[3*j]*(np.eye(2)-np.outer(unit,unit))/rho[j]
            residual = mv(g,x)-h
            C = np.vstack((a,g[active]))
            F = np.r_[mv(p,x)+q+mv(C.T,lag),mv(a,x)-b,residual[active]]
            if norm(F)<=1e-10:
                break
            K = np.block([[H,C.T],[C,np.zeros((len(C),len(C)))]])
            step = np.linalg.solve(K,-F)
            x += step[:n]
            lag += step[n:]
        else:
            raise ArithmeticError('circular Newton iteration failed')
        # A polygon can miss a torque bound active on the exact circle.
        if max(residual)>1e-9:
            active = np.r_[active,int(np.argmax(residual))]
        elif min(z)<-1e-9:
            active = active[active!=int(np.argmin(z))]
        else:
            witness = _checked(linear,x,lag[:len(b)],z)
            witness['tangent_normals'] = directions.tolist()
            return witness
        lag = np.r_[lag[:len(b)],z[active]]
    raise ArithmeticError('circular working set did not converge')


def physics(d, ref, sides):
    """Report forces in N, torques in N m and linear acceleration in m/s^2.

    For the circular case sides=1 denotes one tangent row per foot.
    """
    feet = d['meta']['feet']
    k = _feet(d)
    require(feet==list(FEET[:k]), 'unexpected stance order')
    x = np.asarray(ref['x'])
    forces = x[18:].reshape(k,3)
    radius = np.hypot(forces[:,0],forces[:,1])
    margins = MU*forces[:,2]-radius
    ratios = radius/(MU*forces[:,2])
    hard = d['h'][-24:]
    limits = (hard[:12]+hard[12:])/2
    tau = mv(d['G'][-24:-12],x)+(hard[12:]-hard[:12])/2
    effort = limits-np.abs(tau)
    require(norm(limits-d['meta']['limits_Nm'])<=1e-10 and
            norm(limits-np.tile([23.7,23.7,45.43],4))<=1e-10, 'unexpected effort limits')
    require(min(effort)>=-TOL and min(forces[:,2])>=5-TOL and max(forces[:,2])<=250+TOL,
            'effort or normal force violation')
    fz = []
    friction = []
    torque = []
    for row in ref['active']:
        j, face = divmod(row,sides+2)
        if j>=k:
            offset = row-k*(sides+2)
            u = offset%12
            require(abs(tau[u]-(1 if offset<12 else -1)*limits[u])<=TOL, 'wrong signed effort row')
            torque.append(JOINTS[u])
        elif face<sides:
            friction.append([feet[j],face])
        else:
            fz.append([feet[j],'upper' if face==sides else 'lower'])
    require(torque==[JOINTS[j] for j in np.flatnonzero(effort<=1e-7)], 'active effort identity')
    mass = d['meta']['weight_N']/9.81
    gravity = np.array([0.,0.,-9.81])
    com = forces.sum(axis=0)/mass + gravity
    require(norm(mv(d['A'][:3,:18],x[:18])/mass-com)<=TOL, 'COM acceleration mismatch')
    return dict(base_accel_m_s2=x[:3].tolist(),com_accel_m_s2=com.tolist(),
                forces_N=forces.tolist(), normal_sum_N=float(forces[:,2].sum()),
                friction_faces=friction, normal_bounds=fz, torque_bounds=torque,
                torque_Nm=tau.tolist(), effort_slack_Nm=effort.tolist(),
                min_effort_slack_Nm=float(min(effort)), cone_margin_N=margins.tolist(),
                min_cone_margin_N=float(min(margins)), peak_cone_ratio=float(max(ratios)),
                simultaneous=bool(friction and torque), full_objective=ref['f']+ref['constant'],
                witness=ref)


def load_snapshots(folder):
    """Read the original four loaded tasks and matching rest vectors."""
    root = Path(folder)
    receipt = json.loads((root/'receipt.json').read_text())
    for name in ('design.json','instances.npz'):
        require(sha(root/name)==receipt[name], 'unverified source '+name)
    design = json.loads((root/'design.json').read_text())
    require(design['experiment']=='stress', 'expected stress data')
    cases = {}
    with np.load(root/'instances.npz',allow_pickle=False) as inputs:
        for name in NAMES:
            rest = name.replace('_push','_rest')
            d = {key:inputs[name+'_'+key] for key in KEYS}
            d.update(design['instances'][name])
            require(all(np.array_equal(d[key], inputs[rest+'_'+key]) for key in KEYS if key!='q'),
                    'rest and load differ beyond their targets')
            require(np.array_equal(d['q'][:3],[-1000.,500.,-600.]) and not np.any(d['q'][3:]) and
                    not np.any(inputs[rest+'_q']), 'unexpected task')
            k = _feet(d)
            require(np.array_equal(d['P'].diagonal(), np.r_[np.full(6,100.),np.ones(12),
                                                              np.full(3*k,.0001)]), 'unexpected weights')
            cases[name] = (d, design['instances'][rest]['ref']['x'])
    return cases, {name:receipt[name] for name in ('design.json','instances.npz')}


def analyze(folder):
    cases, source = load_snapshots(folder)
    outputs = {}
    for name,(d,rest) in cases.items():
        original = _checked(d, *(d['ref'][key] for key in ('x','y','z')))
        require(original['active']==d['ref']['active'] and
                abs(original['f']-d['ref']['f'])<=TOL, 'archived optimum mismatch')
        group = {'outer_square':physics(d,original,4)}
        previous = math.inf
        for sides in SIDES:
            inner = inner_polygon(d,sides)
            point = verified_reference(inner,rest)
            result = physics(d,point,sides)
            require(result['min_cone_margin_N']>=-TOL, 'inner polygon outside the cone')
            require(point['f']<=previous+TOL, 'failure of nested objective order')
            previous = point['f']
            group[f'inner_{sides}'] = result
        circle = circular_reference(d,group['inner_64']['witness'])
        exact = physics(d,circle,1)
        require(exact['min_cone_margin_N']>=-TOL, 'physical cone violation')
        require(original['f']-TOL<=circle['f']<=previous+TOL, 'circular cost outside bounds')
        group['circle'] = exact
        outputs[name] = dict(feet=d['meta']['feet'], limits_Nm=d['meta']['limits_Nm'], variants=group)
    counts = {key:sum(item['variants'][key]['simultaneous'] for item in outputs.values())
              for key in outputs[NAMES[0]]['variants']}
    return dict(scope='Offline friction sensitivity only. No service times or robot trials.',
                source=source, audit_sha256={p.name:sha(p) for p in
                    (Path(__file__),Path(__file__).with_name('audit_qps.py'))},
                numpy=np.__version__, mu=MU, polygon_sides=SIDES, joints=JOINTS,
                cone_margin='mu fz minus the Euclidean tangential norm, N',
                peak_cone_ratio='maximum Euclidean tangential norm divided by mu fz',
                activity='Rows within 1e-7 of equality with multipliers above 1e-8. Indices start at 0.',
                geometry='Outer axis square. Inner axis square. Finer inscribed polygons share diagonal '
                         'vertices. Circle uses one supporting row at each optimum force.',
                simultaneous_counts=counts, cases=outputs)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--stress-data', type=Path, required=True)
    parser.add_argument('--out', type=Path, required=True, help='new JSON file')
    args = parser.parse_args()
    require(not args.out.exists(), 'output exists')
    report = analyze(args.stress_data)
    put_json(args.out,report)
    print(json.dumps(report['simultaneous_counts']))


if __name__=='__main__':
    main()
