"""Replay cold working-set decisions on two archived inputs, or audit the traces offline."""
import argparse
import json
from pathlib import Path
import subprocess

import numpy as np

from ..native.analyze import raw_cases, resolve, save
from ..native.quality import norm, reference, PRIMAL, OBJECTIVE
from .build import ADAPTER, FLAGS, REF, UPSTREAM, need, presets, sha, sources

MASKS = (0, 1, 128, 129, 894, 895, 1022, 1023)
PATCHED = '2c65921ca00643aaadcf4dcedb8b192ad220778aa0a5b0ace16cd91a429336a5'


def selected(path):
    d, meta, guard = resolve(path, False)
    need(meta['phase']=='ablate' and meta['run']==0 and meta['slot'] is None, 'need full ablation')
    need(meta['build']['versions']['qpOASES']==REF and
         meta['build']['sources']['solvers.cpp']==ADAPTER, 'adapter mismatch')
    cases, repeats = {}, {}
    for spec, a in raw_cases(d, meta):
        N = spec['n']
        need(N in (10,40) and spec['seed']==spec['yaw']==0 and not a['A'].size, 'wrong case')
        data = {k:a[k] for k in ('P','q','G','h','A','b')}
        wire = b''.join(np.asarray(data[k],dtype='<f8').tobytes(order='C') for k in ('P','q','G','h'))
        need(cases.setdefault(N,(data,wire))[1]==wire, 'matrices changed across masks')
        for mask in MASKS:
            rows = a['rows']
            r = rows[(rows['mask']==mask)&(rows['index']>=0)]
            if len(r):
                need((N,mask) not in repeats and list(r['index'])==[0,1,2] and
                     np.all(r['ok']==1) and np.all(r['observed_mask']==mask), 'missing repeats')
                repeats[N,mask] = r
    need(set(repeats)=={(N,m) for N in (10,40) for m in MASKS}, 'incomplete design')
    record = dict(manifest=sha((d/'manifest.json').read_bytes()), cpu=guard['cpu'],
                  binary=meta['build']['binary'], inputs={str(n):sha(cases[n][1]) for n in cases})
    return cases, repeats, record


def follow(trace, N, mask, a, measured, optimum):
    n, m = 12*N, 24*N
    lines = iter(trace.decode('ascii').splitlines())
    def row(label, cast=int):
        words = next(lines).split()
        need(words and words[0]==label, 'expected '+label+' in probe record')
        return list(map(cast,words[1:]))
    horizon, option, far, ramp, initial = row('options')
    need((horizon,option,far,ramp,initial)==(N,mask,1,1-(mask&1),0 if mask&128 else -1),
         'preset changed')
    def snapshot(name):
        fx, ac, bounded, ramps, lo, hi, umin, umax = row(name,float)
        status = row('state')
        need(len(status)==n+m and set(status)<={-1,0,1} and
             sum(map(abs,status[:n]))==fx and sum(map(abs,status[n:]))==ac, 'auxiliary counts')
        need(0<=bounded<=n and np.isfinite([lo,hi,umin,umax]).all() and lo<=hi and umin<=umax,
             'invalid auxiliary data')
        return dict(nFX=int(fx), nAC=int(ac), bounded=int(bounded), ramp_calls=int(ramps),
                    lower=status[:n].count(-1), upper=status[:n].count(1),
                    bound_dual_range=[lo,hi], row_upper_range=[umin,umax]), status
    before, old = snapshot('before')
    after, ws = snapshot('after')
    need(old==ws and before['ramp_calls']==0 and after['ramp_calls']==ramp, 'initial ramp')
    expected = set(map(int,measured['iterations']))
    need(len(expected)==1, 'recorded nWSR differs across repeats')
    steps = expected.pop()
    edits = dict(bound_add=0,bound_remove=0,row_add=0,row_remove=0)
    same = multi = zero_steps = reramp = 0
    for i in range(steps):
        iteration, idx, bound, side, zero, *delta = row('step')
        need(iteration==i and bound in (0,1) and side in (-1,0,1,2) and zero in (0,1)
             and len(delta)%3==0 and (side==2 or 0<=idx<(n if bound else m)), 'step layout')
        same += not delta
        multi += len(delta)>3
        zero_steps += zero
        reramp += zero and side!=2
        seen = set()
        for j in range(0,len(delta),3):
            k, left, right = delta[j:j+3]
            need(0<=k<n+m and k not in seen and ws[k]==left and left!=right and
                 right in (-1,0,1), 'invalid working set transition')
            seen.add(k)
            kind = 'bound' if k<n else 'row'
            edits[kind+'_remove'] += left!=0
            edits[kind+'_add'] += right!=0
            ws[k] = right
    rc, p, d, nwsr, fx, ac, ramps = row('result')
    need(rc==p==d==0 and np.all(measured['status']==rc) and np.all(measured['primal_code']==p)
         and nwsr==steps and ramps==ramp*(1+reramp), 'return, nWSR or ramp count mismatch')
    need(ws==row('final') and sum(map(abs,ws[:n]))==fx and sum(map(abs,ws[n:]))==ac,
         'terminal working set')
    x, y = np.array(row('x',float)), np.array(row('y',float))
    need(next(lines,None) is None and x.shape==(n,) and y.shape==(n+m,) and
         np.isfinite(x).all() and np.isfinite(y).all(), 'solution shape')
    # Original variables have no box limits. All supplied general rows are upper inequalities.
    P,q,G,h = (a[k] for k in ('P','q','G','h'))
    z, v = -y[n:], G@x-h
    kkt = dict(primal=norm(np.maximum(0.,v)), dual=norm(np.minimum(0.,z)),
               unused_bounds=norm(y[:n]), stationarity=norm(P@x+q+G.T@z), complementarity=norm(z*v))
    f = float(0.5*x@P@x+q@x)
    rel = abs(f-optimum['optimum'])/max(1.,abs(optimum['optimum']))
    delta = norm(measured['x'][:,:n]-x)
    err = norm(x-optimum['x'])
    active = np.abs(G@np.array(optimum['x'])-h)<=1e-7
    need(fx==0 and np.array_equal(ws[n:],active.astype(int)), 'terminal active identities')
    need(delta<=1e-7 and err<=1e-6 and rel<=OBJECTIVE and max(kkt.values())<=1e-6 and
         kkt['primal']/max(1.,norm(h))<=PRIMAL, 'solution verification')
    return dict(horizon=N,mask=mask,far_bounds=far,initial_status=initial,ramping=ramp,
                before=before,after=after,nWSR=nwsr,repeats=len(measured),**edits,
                unchanged_steps=same,multi_index_steps=multi,zero_steps=zero_steps,
                reramps=ramps-ramp,final_nFX=fx,final_nAC=ac,objective=f,
                relative_gap=rel,vs_record_N=delta,vs_reference_N=err,kkt=kkt)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    mode = parser.add_mutually_exclusive_group(required=True)
    mode.add_argument('--build',type=Path)
    mode.add_argument('--verify',type=Path)
    parser.add_argument('--ablate',required=True,type=Path)
    parser.add_argument('--out',required=True,type=Path)
    args = parser.parse_args()
    cases, repeats, record = selected(args.ablate)
    folder = args.verify or args.out
    if args.build:
        meta = json.loads((args.build/'build.json').read_text())
        exe = args.build/'probe'
        need(sha(exe.read_bytes())==meta['executable'], 'probe changed')
        manifest = dict(build=meta, ablation=record, traces={})
    else:
        manifest = json.loads((folder/'manifest.json').read_text())
        need(manifest['ablation']==record, 'ablation record mismatch')
        meta = manifest['build']
    need(meta['qpOASES']==REF and meta['adapter']==ADAPTER and meta['upstream']==UPSTREAM
         and meta['presets']==sha(presets()) and meta['patched']==PATCHED and meta['flags']==FLAGS
         and meta['sources']==sources(), 'nonmatching build inputs')
    args.out.mkdir()
    traces = {}
    for N, mask in sorted(repeats):
        name = f'n{N}-mask{mask}.txt'
        path = folder/name
        if args.build:
            print('observing',name,flush=True)
            with path.open('xb') as stream:
                subprocess.run([exe,str(N),str(mask)], input=cases[N][1],stdout=stream,check=True)
            manifest['traces'][name] = sha(path.read_bytes())
        traces[N,mask] = path.read_bytes()
        need(sha(traces[N,mask])==manifest['traces'][name], 'trace hash '+name)
    need(len(manifest['traces'])==16, 'extra traces')
    if args.build:
        save(folder/'manifest.json',manifest)
    opt = {N:reference(a,a['q']) for N,(a,_) in cases.items()}
    rows = [follow(raw,N,mask,cases[N][0],repeats[N,mask],opt[N]) for (N,mask),raw in traces.items()]
    save(args.out/'summary.json',dict(manifest=sha((folder/'manifest.json').read_bytes()),
         auditor=sha(Path(__file__).read_bytes()), comparisons=sum(r['repeats'] for r in rows),
         reference_kkt={str(N):r['kkt_residuals'] for N,r in opt.items()}, rows=rows))
    print('Verified 16 cold initializations against 48 archived calls.')


if __name__ == '__main__':
    main()
