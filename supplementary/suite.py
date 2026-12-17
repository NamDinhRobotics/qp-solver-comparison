"""One fresh process per study. Keep a single CPU and a single guard across the block."""
import argparse, hashlib, os, sys, subprocess, time, json
from pathlib import Path
from supplementary.common import save, roster, need
NAMES=('interface_ablation','structured_solvers','robot_model_validation','matched_accuracy','crossover_sensitivity')

def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()

def source_hashes():
    root=Path(__file__).resolve().parents[1]
    files=list(root.glob('*.py'))+[p for p in (root/'supplementary').rglob('*')
          if p.suffix in ('.py','.c','.cpp') and p.name!='analyze.py' and not p.name.startswith('test_')
          and p.parent.name!='statistical_analysis']
    return {str(p.relative_to(root)):digest(p) for p in sorted(files)}

def main():
    p=argparse.ArgumentParser()
    p.add_argument('--run',required=True,type=int,choices=range(3))
    p.add_argument('--out',required=True,type=Path)
    p.add_argument('--groups',nargs='+',choices=NAMES)
    a=p.parse_args()
    need(len(os.sched_getaffinity(0))==1,'Use the guarded launcher')
    a.out.mkdir()
    groups=list(a.groups or NAMES)
    j=2*a.run%len(groups)
    groups=groups[j:]+groups[:j]
    env=roster()
    print('Versions',env,flush=True)
    manifest=dict(run=a.run,groups=groups,environment=env,source_sha256=source_hashes(),completed={})
    for key in groups:
        target=a.out/key
        print('Starting',key,flush=True)
        start=time.time()
        subprocess.run([sys.executable,'-m','supplementary.'+key,'--run',str(a.run),'--out',str(target)],check=True)
        files={str(f.relative_to(a.out)):digest(f) for f in target.rglob('*') if f.is_file() and f.suffix!='.so'}
        need(files,'No evidence')
        manifest['completed'][key]=dict(start=start,end=time.time(),files=files)
        save(a.out/(key+'.receipt.json'),manifest['completed'][key])
        print('Finished',key,flush=True)
    need(manifest['source_sha256']==source_hashes(),'Measurement code changed')
    save(a.out/'receipt.json',manifest)

if __name__=='__main__':main()
