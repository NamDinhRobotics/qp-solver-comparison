"""Replay, match and validate every WBC single call and batch from saved replies."""
import argparse
import json
import math
from pathlib import Path
import numpy as np
from .__main__ import sha, dump, NAMES, MODES, SIZES, FIELDS, inputs

ANS=[('x','<f8',30),('code','<i4'),('rounds','<i4')]
SINGLE=np.dtype([('i','<i4'),('method','<i4'),('ns','<i8')]+ANS)
HEAD=np.dtype([('i','<i4'),('B','<i4'),('arm','<i4'),('j','<i4'),('ns','<i8')])
assert SINGLE.itemsize==264 and HEAD.itemsize==24 and np.dtype(ANS).itemsize==248

def kkt(d,qs,x):
    """Estimate multipliers by independent least squares in original coordinates."""
    assert x.shape==qs.shape and np.isfinite(qs).all() and np.isfinite(x).all()
    P,q,G,h,A,b=[d[k] for k in FIELDS]
    def inf(y):
        return np.max(np.abs(y),axis=1,initial=0.)
    slack=x@G.T-h
    grad=x@P.T+qs
    actives,groups=np.unique(abs(slack)<=1e-7,axis=0,return_inverse=True)
    rows=np.zeros((len(x),5))
    rows[:,0]=inf(x@A.T-b)
    rows[:,1]=inf(slack.clip(0))
    for i,active in enumerate(actives):
        keep=groups.reshape(-1)==i
        C=np.vstack((A,G[active]))
        yz=np.linalg.lstsq(C.T,-grad[keep].T,rcond=None)[0].T
        z=yz[:,len(b):]
        rows[keep,2]=inf(grad[keep]+yz@C)
        rows[keep,3]=inf((-z).clip(0))
        rows[keep,4]=inf(z*slack[keep][:,active])
    assert np.isfinite(rows).all()
    return rows

def stats(ns):
    ns=np.sort(np.asarray(ns,dtype=np.int64))
    assert ns.ndim==1 and len(ns)>0 and ns[0]>0
    return dict(n=len(ns),median_us=float(np.median(ns)*.001),
                p99_us=float(ns[math.ceil(len(ns)*.99)-1]*.001),max_us=float(ns[-1]*.001),
                over_1ms=int((ns>1_000_000).sum()))

def scan(f,d,count,warm):
    size=count+warm
    one=np.fromfile(f,dtype=SINGLE,count=size*6).reshape(size,6)
    assert np.all(one['i']==np.arange(-warm,count)[:,None])
    assert np.all(np.sort(one['method'],axis=1)==np.arange(6)[None,:])
    assert one['ns'].min()>0
    one=np.take_along_axis(one,np.argsort(one['method'],axis=1),axis=1)
    allrows={}
    for k,name in enumerate(MODES):
        a=one[:,k]
        row=stats(a['ns'][warm:])
        if k<3:
            check=kkt(d,d['qs'],a['x'])
            good=(a['code']==0)&(check.max(axis=1)<=1e-6)
            delta=abs(a['x']-one[:,0]['x'])
            row.update(good=int(good[warm:].sum()),warm_good=int(good[:warm].sum()),
                       code_errors=int((a['code']!=0).sum()),abs_kkt_max=check.max(axis=0).tolist(),
                       max_dx_host=float(delta.max()),rounds=[int(a['rounds'].min()),int(a['rounds'].max())])
        allrows[name]=row
    by_size={}
    for B in SIZES:
        if B>count:
            continue
        rec=[]
        for t in range(-5,100):
            arms=set()
            for _ in range(2):
                meta=np.fromfile(f,dtype=HEAD,count=1)[0]
                a,j=int(meta['arm']),int(meta['j'])
                assert meta['B']==B and meta['i']==t and meta['ns']>0 and a in (0,1)
                assert j==warm+((t+5)*B)%(count-B+1)
                arms.add(a)
                z=np.fromfile(f,dtype=ANS,count=B)
                assert len(z)==B
                rec.append((a,int(meta['ns']),t,j,z))
            assert arms=={0,1}
        by_size[str(B)]={}
        for arm in (0,1):
            keep=[r for r in rec if r[0]==arm]
            ns=[r[1] for r in keep if r[2]>=0]
            idx=np.concatenate([np.arange(r[3],r[3]+B) for r in keep])
            vals=np.concatenate([r[4] for r in keep])
            check=kkt(d,d['qs'][idx],vals['x'])
            dx=np.max(abs(vals['x']-one[idx,arm]['x']),axis=1)
            good=(vals['code']==0)&(check.max(axis=1)<=1e-6)&(dx<=1e-7)
            row=stats(ns)
            row.update(per_problem_us=row['median_us']/B,n_checked=len(vals),
                       good=int(good[5*B:].sum()),warm_good=int(good[:5*B].sum()),
                       abs_kkt_max=check.max(axis=0).tolist(),max_dx_single=float(dx.max()))
            by_size[str(B)][MODES[arm]]=row
    assert not f.read(1)
    return dict(single=allrows,batches=by_size)

def verify(folder):
    info=json.loads((folder/'design.json').read_text())
    hashes=json.loads((folder/'receipt.json').read_text())
    assert set(hashes)=={'design.json'}|{n+'.'+s for n in NAMES for s in ('raw','log','npz')}
    assert all(sha(folder/f)==v for f,v in hashes.items())
    assert list(NAMES)==info['names'] and list(MODES)==info['modes'] and list(SIZES)==info['batches']
    count,warm=info['count'],info['warm']
    rows={}
    for name in NAMES:
        with np.load(folder/(name+'.npz'),allow_pickle=False) as tmp:
            d={k:tmp[k] for k in tmp}
        expected=inputs(d,count,warm)
        for key in ('qs','M','offset'):
            np.testing.assert_allclose(d[key],expected[key],atol=1e-9,rtol=1e-10)
        E=d['E']
        np.testing.assert_allclose(d['B'],d['G']@E,atol=1e-10)
        np.testing.assert_allclose(d['A']@E,0.,atol=1e-9)
        np.testing.assert_allclose(E.T@d['P']@E,np.eye(12),atol=1e-9)
        np.testing.assert_allclose(d['M'],-E@E.T,atol=1e-9)
        with (folder/(name+'.raw')).open('rb') as f:
            rows[name]=scan(f,d,count,warm)
        rows[name]['device']=(folder/(name+'.log')).read_text().strip()
    return dict(rows=rows,count=count,warm=warm,source=info['source'],binary=info['binary'])

def main():
    p=argparse.ArgumentParser()
    p.add_argument('folder',type=Path)
    p.add_argument('--out',type=Path,required=True)
    a=p.parse_args()
    doc=verify(a.folder)
    dump(a.out,doc)
    for n,row in doc['rows'].items():
        print(n,[(k,r.get('good'),round(r['median_us'],2)) for k,r in row['single'].items()])

if __name__=='__main__':
    main()
