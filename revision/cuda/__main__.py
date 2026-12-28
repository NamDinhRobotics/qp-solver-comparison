"""Collect randomized matched CPU/CUDA trials. No data are synthesized as timings."""
import argparse
import hashlib
import json
import os
import subprocess
from pathlib import Path
import numpy as np

NAMES=('synthetic','nominal_0123_rest','nominal_0123_push')
MODES=('host','resident','reload','empty','return_all','return_x')
SIZES=(1,8,64,512)
FIELDS=('P','q','G','h','A','b')
def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()

def dump(path,doc):
    with path.open('x') as f:
        json.dump(doc,f,indent=2,allow_nan=False,sort_keys=True)
        f.write('\n')

def inputs(d,count,warm):
    """Metric projection in ker A. Solve the free part for each new q."""
    P,q,G,h,A,b=[np.array(d[k],dtype='<f8') for k in FIELDS]
    if (P.shape,q.shape,G.shape,h.shape,A.shape,b.shape)!=((30,30),(30,),(48,30),(48,),(18,30),(18,)):
        raise ValueError('unexpected QP sizes')
    if not np.array_equal(P,np.diag(P.diagonal())) or P.diagonal().min()<=0.:
        raise ValueError('cost must be a positive diagonal matrix')
    D=np.diag(P.diagonal()**-.5)
    R=A@D
    Z=np.linalg.qr(R.T,mode='complete')[0][:,18:]
    E=D@Z
    offset=D@np.linalg.lstsq(R,b,rcond=None)[0]
    M=-E@E.T
    B=G@E
    assert np.linalg.matrix_rank(R)==18 and np.max(abs(A@E))<1e-9
    assert np.max(abs(A@offset-b))<1e-9 and np.max(abs(E.T@P@E-np.eye(12)))<1e-10
    times=np.arange(-warm,count,dtype=float)[:,None]
    dq=0.001*np.maximum(1.,np.abs(q[:3]))*np.sin(times*np.array([.013,.017,.019]))
    qs=np.tile(q,(warm+count,1))
    qs[:,:3]+=dq
    return dict(P=P,q=q,G=G,h=h,A=A,b=b,M=M,offset=offset,E=E,B=B,qs=qs)

def packed(d):
    def pack(keys):
        return b''.join(np.asarray(d[k],dtype='<f8',order='C').tobytes() for k in keys)
    data=pack(('M','offset','E','B','G','h'))
    matrices=pack(FIELDS)
    assert len(data)==3354*8 and len(matrices)==23808
    return data+pack(('qs',))+matrices

def main():
    from revision.audit_qps import cases,dense
    import problems
    p=argparse.ArgumentParser()
    p.add_argument('--out',type=Path,required=True)
    p.add_argument('--count',type=int,default=10000)
    p.add_argument('--warm',type=int,default=50)
    a=p.parse_args()
    exe=Path(os.environ['RICO_CUDA']).resolve()
    a.out.mkdir()
    obj=cases('stress')
    obj['synthetic']=dense(problems.wbc_id(seed=0))
    design=dict(count=a.count,warm=a.warm,names=NAMES,modes=MODES,batches=SIZES,seed=73031,
                repeats=100,batch_warm=5,source=sha(Path(__file__).with_name('wbc.cu')),
                binary=sha(exe),pause_ms=10,single_block=50,batch_block=4)
    for k in ('flags','nvcc','compiler','hashes'):
        design[k]=(exe.parent/(k+'.txt')).read_text().strip()
    assert design['hashes'].split()==[design['source'],design['binary']]
    dump(a.out/'design.json',design)
    for i,name in enumerate(NAMES):
        d=inputs(obj[name],a.count,a.warm)
        with (a.out/(name+'.npz')).open('xb') as f:
            np.savez(f,**d)
        with (a.out/(name+'.raw')).open('xb') as out, (a.out/(name+'.log')).open('xb') as log:
            subprocess.run([str(exe),str(a.count),str(a.warm),str(design['seed']+i)],
                           input=packed(d),stdout=out,stderr=log,check=True)
        print(name,'complete',flush=True)
    dump(a.out/'receipt.json',{p.name:sha(p) for p in a.out.iterdir()})

if __name__=='__main__':
    main()
