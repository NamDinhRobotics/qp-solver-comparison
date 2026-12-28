"""Untimed local fixed-delay scan. Write a fresh JSON file after all checks."""
import argparse
import hashlib
import json
from pathlib import Path
import platform

import numpy as np
import scipy

from revision.closed_loop.audit import independent_model, need, norm
from revision.closed_loop.model import DT
from .model import PLANTS, analytic, augmented, controller, fixed_point, reference

HORIZONS = (10,40)
INTERVALS = 300
WIDTH_MS = .001


def radius(matrix):
    r = float(np.max(np.abs(np.linalg.eigvals(matrix))))
    need(np.isfinite(r), 'nonfinite radius')
    return r


def crossings(grid, sample):
    """Refine only strict sign changes on the supplied grid."""
    found = []
    for left,right in zip(grid,grid[1:]):
        need(left['delay_ms']<right['delay_ms'], 'unordered grid')
        if (left['rho']-1.)*(right['rho']-1.)>=0.:
            continue
        a,b = left,right
        while b['delay_ms']-a['delay_ms']>WIDTH_MS:
            mid = sample(.5*(a['delay_ms']+b['delay_ms']))
            if mid['rho']==1.:
                a=b=mid
                break
            if (a['rho']<1.)==(mid['rho']<1.):
                a = mid
            else:
                b = mid
        need((a['rho']-1.)*(b['rho']-1.)<=0., 'lost bracket')
        found.append(dict(grid_ms=[left['delay_ms'],right['delay_ms']], left=a, right=b,
                          direction='up' if left['rho']<1. else 'down'))
    return found


def scan(plant, blocks, law):
    A, B = independent_model()
    point, equilibrium = fixed_point(plant,blocks,law)
    F, _, whole, _ = analytic(plant,0.)
    K = law[:,:12]
    immediate = F+whole @ K
    stale = np.block([[F,whole],[K,np.zeros((12,12))]])
    errors = {}
    sampled = {}

    def check(label, value, limit):
        need(np.isfinite(value) and value<=limit, f'{plant}: {label} discrepancy {value}')
        errors[label] = max(errors.get(label,0.),value)

    def sample(ms):
        delay = ms/1000.
        parts = analytic(plant,delay)
        alt = reference(plant,delay,A,B)
        for name,x,y in zip(('F','old','new','gravity'),parts,alt,strict=True):
            check(name,norm(x-y),1.e-12)
        check('constant_input',norm(parts[1]+parts[2]-whole),1.e-12)
        M,b = augmented(parts,law)
        alt_M,alt_b = augmented(alt,blocks[:12])
        check('fixed_point',norm(M @ point+b-point),1.e-8)
        check('augmented_map',norm(alt_M-M),3.e-6)
        check('affine_offset',norm(alt_b-b),3.e-6)
        r, alt_r = radius(M),radius(alt_M)
        check('radius',abs(r-alt_r),1.e-6)
        if delay==0.:
            check('zero_upper_left',norm(M[:12,:12]-immediate),1.e-12)
            check('zero_memory',norm(M[:12,12:]),1.e-12)
            check('zero_radius',abs(r-radius(immediate)),1.e-9)
        elif delay==DT:
            check('full_map',norm(M-stale),1.e-12)
            check('full_radius',abs(r-radius(stale)),1.e-9)
        row = dict(delay_ms=ms,rho=r,crosscheck_rho=alt_r)
        sampled[ms] = row
        return row

    grid = [sample(float(ms)) for ms in np.linspace(0.,1000.*DT,INTERVALS+1)]
    need('zero_radius' in errors and 'full_radius' in errors, 'missing endpoint')
    brackets = crossings(grid,sample)
    # Report near-unity samples separately, including a possible exact grid hit.
    near = [v for v in sampled.values() if abs(v['rho']-1.)<=1.e-8]
    disagree = [v for v in sampled.values()
                if np.sign(v['rho']-1.) != np.sign(v['crosscheck_rho']-1.)]
    return dict(equilibrium=equilibrium,zero_delay_rho=grid[0]['rho'],
                full_delay_rho=grid[-1]['rho'],grid=grid,brackets=brackets,
                near_unity=near,sign_disagreements=disagree,checked_samples=len(sampled),
                max_discrepancies=errors)


def sources():
    root = Path(__file__).resolve().parents[2]
    names = ('problems.py','warmstart_controlled.py','revision/closed_loop/model.py',
             'revision/closed_loop/audit.py','revision/actuation/__init__.py',
             'revision/actuation/model.py','revision/actuation/__main__.py')
    return {name:hashlib.sha256((root/name).read_bytes()).hexdigest() for name in names}


def calculate():
    source = sources()
    results = {}
    for n in HORIZONS:
        blocks, law, checks = controller(n)
        plants = {label:scan(label,blocks,law) for label in PLANTS}
        old,new = (plants[p]['equilibrium'] for p in PLANTS)
        for key in ('state','force_N'):
            need(norm(np.subtract(old[key],new[key]))<1.e-8, 'standing equilibria differ')
        results[str(n)] = dict(law=law.tolist(),checks=checks,plants=plants)
    need(source==sources(),'changed implementation')
    return dict(schema=1, timed=False, period_ms=1000.*DT, grid_intervals=INTERVALS,
                bracket_max_width_ms=WIDTH_MS, near_unity_tolerance=1.e-8,
                scope='Local unforced standing with a fixed command switch each tick',
                controller='Forward Euler with absolute force penalty and no extra terminal cost',
                source=source, software=dict(platform=platform.system(),python=platform.python_version(),
                                             numpy=np.__version__,scipy=scipy.__version__),
                horizons=results)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--out',type=Path,required=True,help='new JSON file')
    args = parser.parse_args()
    need(not args.out.exists(),'output already exists')
    report = calculate()
    payload = json.dumps(report,indent=2,allow_nan=False)
    with args.out.open('x') as f:
        f.write(payload+'\n')
    for n,row in report['horizons'].items():
        for label,d in row['plants'].items():
            print(n,label,'endpoint radii',d['zero_delay_rho'],d['full_delay_rho'],
                  'brackets (ms)',[(r['left']['delay_ms'],r['right']['delay_ms']) for r in d['brackets']],
                  'sign disagreements',len(d['sign_disagreements']))


if __name__ == '__main__':
    main()
