"""Print a recording plan or run selected timing blocks into a new campaign tree."""
import argparse
from dataclasses import dataclass
import os
from pathlib import Path
import shlex
import subprocess
import sys

from .provenance import ROOT, RAW, items, need, plan, trial

@dataclass(frozen=True)
class Job:
    group: str
    name: str
    cpu: int
    module: str
    args: tuple
    paced: bool
    gpu: bool

def _blocks(v):
    for key in RAW:
        for i,name in enumerate(items(v[key])):
            cpu=v['cpu'].get(key,v['cpu']['main'])
            if key in ('stress','accuracy'):
                cmd=('audit_qps',key,'--repeats','100')
            elif key in ('mixed','polygon'):
                cmd=(key,'--stress-data','@stress')
            elif key in ('cuda','warp'):
                cmd=(key,'--count','10000','--warm','50')
            elif key=='sweep':
                cmd=('native','--phase','sweep','--run',str(i))
            elif key=='ablate':
                cmd=('native','--phase','ablate')
                if len(items(v[key]))==4:
                    cmd+=('--slot',str(i))
            elif key=='tails':
                cmd=('native','--phase','tail-hot' if 'tail-hot' in name else 'tail-fast')
                if len(items(v[key]))==6 and cmd[-1]=='tail-fast':
                    cmd+=('--slot',str(i))
            elif key=='cadence':
                cmd=('cadence','--run',str(i+1))
            elif key=='auxiliary':
                cmd=(key,'--build','@probe','--ablate','@ablate')
            elif key in ('online','recovery','persistent','roster'):
                cmd=(key,'--run',str(i))
            elif key=='dynamic':
                _,seed,h,_=name.split('-')
                hlist=('10','20') if h=='10' and not any(
                    s.startswith('dyn-'+seed+'-20-') for s in v[key]) else (h,)
                cmd=('batch','dynamic','--run',seed,'--horizons',*hlist)
            else:
                raise ValueError('unknown experiment '+key)
            yield Job(key,name,cpu,cmd[0],cmd[1:],key not in ('stress','cadence','auxiliary'),key in ('cuda','warp'))

def jobs(v):
    """Keep both implementation orders even when collecting just the GPU blocks."""
    sequence = list(_blocks(v))
    gpu = {j.name:j for j in sequence if j.gpu}
    added = False
    for job in sequence:
        if not job.gpu:
            yield job
        elif not added:
            for i,(a,b) in enumerate(zip(v['cuda'],v['warp'],strict=True)):
                for n in ((a,b) if i%2==0 else (b,a)):
                    yield gpu[n]
            added=True

def launch(job,root,scheme,attempts,execute):
    env=dict(os.environ,RICO_PACED=str(int(job.paced)),QPBENCH_CPUS=str(job.cpu))
    target=root/job.name
    args=list(job.args)
    if job.group=='auxiliary' and execute:
        need('RICO_AUX_BUILD' in env and len(scheme['ablate'])==1,'need the auxiliary build and one ablation')
        args[args.index('@probe')]=env['RICO_AUX_BUILD']
        args[args.index('@ablate')]=str(root/scheme['ablate'][0])
    if job.group=='roster' and execute:
        need('RICO_HPIPM_ROOT' in env and 'RICO_ROSTER_LIB' in env,'build both Python extensions')
        prefix=Path(env['RICO_HPIPM_ROOT']).resolve()
        for variable,sub in [('LD_LIBRARY_PATH','install/lib'),('PYTHONPATH','python')]:
            path=prefix/sub
            need(path.is_dir(),'HPIPM stage not found')
            env[variable]=os.pathsep.join(x for x in (str(path),env.get(variable)) if x)
    if job.gpu:
        var='RICO_WARP_BINARY' if job.group=='warp' else 'RICO_CUDA'
        if execute:
            need(var in env and os.access(env[var],os.X_OK),'missing '+var)
            env['RICO_CUDA']=env[var]
    if '@stress' in args and execute:
        args[args.index('@stress')]=str(trial(root/scheme['stress']))
    cmd=[sys.executable,'-B','-m','revision.guard','--cpu',str(job.cpu),'--attempts',str(attempts)]
    if job.gpu:
        cmd.append('--gpu')
    cmd.extend([str(target),sys.executable,'-B','-m','revision.'+job.module,*args])
    print('RICO_PACED='+env['RICO_PACED'],shlex.join(cmd),flush=True)
    if execute:
        subprocess.run(cmd,env=env,cwd=ROOT.parent,check=True)

def main():
    ap=argparse.ArgumentParser(description=__doc__)
    ap.add_argument('--data',type=Path,required=True,help='a new folder outside the repository')
    ap.add_argument('--only',nargs='+',help='one or more group names or job labels')
    ap.add_argument('--attempts',type=int,default=2)
    ap.add_argument('--execute',action='store_true',help='run the selected blocks, otherwise print only')
    a=ap.parse_args()
    if not __debug__:
        ap.error('enable assertions')
    scheme=plan()
    ordered=list(jobs(scheme))
    if a.only:
        valid=set(RAW)|{x.name for x in ordered}
        need(set(a.only)<=valid,'unknown job selection')
        ordered=[j for j in ordered if j.group in a.only or j.name in a.only]
    root=a.data.resolve()
    need(not root.is_relative_to(ROOT.parent),'put experiments outside the source tree')
    need(a.attempts>0,'positive attempt count required')
    if a.execute:
        need(sys.platform.startswith('linux'),'Linux sensors required')
        need(all(not (root/j.name).exists() for j in ordered),'never reuse a recording directory')
        if any(j.group in ('mixed','polygon') for j in ordered) and not any(j.group=='stress' for j in ordered):
            need((root/scheme['stress']/'accepted.txt').exists(),'mixed and polygon require a completed stress study')
        root.mkdir(parents=True,exist_ok=True)
    for job in ordered:
        launch(job,root,scheme,a.attempts,a.execute)

if __name__=='__main__':
    main()
