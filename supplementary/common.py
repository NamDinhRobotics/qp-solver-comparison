"""Common file formats for supplementary analyses."""
from pathlib import Path
import argparse, gzip, hashlib, json, math, os, platform, sys
from importlib.metadata import version, PackageNotFoundError
import numpy as np

def parse():
    ap=argparse.ArgumentParser()
    ap.add_argument('--out',required=True,type=Path)
    ap.add_argument('--run',required=True,type=int,choices=range(3))
    ap.add_argument('--smoke',action='store_true')
    a=ap.parse_args()
    a.out.mkdir()
    return a

def save(path,x):
    with path.open('x') as f:
        json.dump(x,f,allow_nan=False,separators=(',',':'))
        f.write('\n')

def dumpgz(path,x):
    with gzip.open(path,'xt',compresslevel=2) as f:
        json.dump(x,f,allow_nan=False,separators=(',',':'))

def readgz(path):
    with gzip.open(path,'rt') as f:return json.load(f)

def need(v,msg='Invalid data'):
    if not v: raise ValueError(msg)

def fingerprint(*xs):
    h=hashlib.sha256()
    for x in xs:
        a=np.asarray(x,dtype='<f8')
        h.update(str(a.shape).encode())
        h.update(a.tobytes())
    return h.hexdigest()

def roster():
    packages={}
    for name in ('numpy','scipy','osqp','piqp','clarabel','cvxopt','daqp','ecos','highspy',
                 'proxsuite','qpalm','quadprog','scs','qpsolvers','hpipm-python','qpSWIFT','pin'):
        try: packages[name]=version(name)
        except PackageNotFoundError:packages[name]=None
    return dict(python=platform.python_version(),platform=platform.system(),kernel=platform.release(),
                arch=platform.machine(),affinity=sorted(os.sched_getaffinity(0)) if hasattr(os,'sched_getaffinity') else None,
                versions=packages)

def verify_runs(paths):
    need(len(paths)==3,'Three separate runs required')
    for i,d in enumerate(paths):
        meta=json.loads((Path(d)/'manifest.json').read_text())
        need(meta['run']==i and not meta.get('smoke'), 'run index or profile')
        yield Path(d),meta
