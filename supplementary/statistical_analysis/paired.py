"""Exploratory percentile intervals. Rows are run clusters, columns are seed or pose clusters."""
import numpy as np
from supplementary.common import need
DRAWS=5000

def interval(estimates,point):
    need(np.isfinite(estimates).all() and np.isfinite(point),'Nonfinite bootstrap')
    return dict(median=float(point),ci95=np.quantile(estimates,[.025,.975]).tolist())

def crossed(a,seed=92748):
    a=np.array(a,dtype=float)
    need(a.ndim==2 and a.shape[0]==3 and a.shape[1]>1 and np.isfinite(a).all(),'incomplete design')
    rng=np.random.default_rng(seed)
    r,c=a.shape
    rows=rng.integers(0,r,(DRAWS,r,1))
    cols=rng.integers(0,c,(DRAWS,1,c))
    values=np.median(a[rows,cols],axis=(1,2))
    return dict(**interval(values,np.median(a)),cells=a.tolist(),per_run=np.median(a,axis=1).tolist())

def block_ratio(a,b,n=10):
    # Preserve the chronological pairs of the 100-step native sequence.
    a,b=map(np.asarray,(a,b))
    need(a.shape==b.shape==(100,) and (a>0).all() and (b>0).all() and 100%n==0)
    rng=np.random.default_rng(38117)
    blocks=rng.integers(0,len(a),(DRAWS,len(a)//n,1))
    i=((blocks+np.arange(n))%len(a)).reshape(DRAWS,len(a))
    return interval(np.median(a[i],axis=1)/np.median(b[i],axis=1), np.median(a)/np.median(b))
