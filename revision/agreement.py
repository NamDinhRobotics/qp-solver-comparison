"""Compare force solutions and objective constants from independent sparse and dense solves."""
import argparse
import hashlib
import json
from pathlib import Path
import numpy as np

def read(path):
    return json.loads(path.read_text())

def dmax(x):
    return float(np.abs(x).max())

def reconcile(data,accuracy):
    if not __debug__:
        raise RuntimeError("Assertions required")
    d=data/'accuracy-02'
    t=d/(d/'accepted.txt').read_text().strip()/'data'
    design=t/'design.json'
    assert hashlib.sha256(design.read_bytes()).hexdigest()==accuracy['design_hash']
    ref=read(design)['instances']['sparse40']['ref']
    with np.load(t/'instances.npz',allow_pickle=False) as a:
        P,q,A,b=[a['sparse40_'+k] for k in ('P','q','A','b')]
    n=40*13
    R=P[n:,n:]
    Q=P[:n,:n]
    assert np.count_nonzero(q[n:])==0 and np.all(P[n:,:n]==0)
    assert np.all(R==np.eye(480)*1e-5) and np.allclose(P,P.T)
    desired=np.linalg.solve(Q,-q[:n])
    xfree=np.linalg.solve(A[:,:n],b)
    # Use explicit contractions independent of the benchmark's BLAS path.
    def energy(v,H):
        return 0.5*float(np.einsum('i,ij,j->',v,H,v))
    cs=energy(desired,Q)
    delta=xfree-desired
    cc=energy(delta,Q)
    assert abs(cs-ref['constant'])<1e-10
    x=np.array(ref['x'])
    js=cs+energy(x,P)+float(np.sum(q*x))
    assert abs(js-cs-ref['f'])<1e-10
    rows=[]
    for version in ('082','084'):
        r=read(data/('run-prox'+version+'-02')/'n40.ref.json')
        controls=np.asarray(r['x'])
        assert controls.shape==(480,)
        states=np.linalg.solve(A[:,:n],b-np.einsum('ij,j->i',A[:,n:],controls))
        full=np.r_[states,controls]
        jc=float(cc+r['optimum'])
        shifted=energy(full,P)+float(np.sum(q*full))+cs
        assert dmax(np.einsum('ij,j->i',A,full)-b)<1.e-10 and abs(shifted-jc)<1.e-8
        assert abs(js-jc)<1e-8 and dmax(x[n:]-controls)<1e-7
        rows.append(dict(version=version,condensed_J=jc,lifted_J=float(shifted),
                         force_difference_N=dmax(x[n:]-controls),
                         first_difference_N=dmax(x[n:n+12]-controls[:12])))
    # Each reported count is for entire cells passing all measured calls.
    checks={}
    for mode in ('default','tight'):
        cells=[r for r in accuracy['rows'] if r['case']=='sparse40' and r['mode']==mode]
        assert len(cells)==11 and all(r['n']==100 for r in cells)
        valid=[r for r in cells if r['quality']==100]
        checks[mode]=dict(complete=[r['solver'] for r in valid],
                         with_kkt=[r['solver'] for r in valid if r['kkt_pass']==100],
                         with_force=[r['solver'] for r in valid if r['action_pass']==100])
    return dict(case='N40 seed 0',sparse_constant=cs,condensed_constant=cc,
                sparse_J=js,checks=checks,comparisons=rows)

if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--data',type=Path,required=True)
    p.add_argument('--accuracy',type=Path,required=True)
    p.add_argument('--out',type=Path,required=True)
    a=p.parse_args()
    if not __debug__:
        raise SystemExit('Assertions required')
    report=reconcile(a.data,read(a.accuracy))
    with a.out.open('x') as f:
        json.dump(report,f,allow_nan=False,indent=2)
        f.write('\n')
