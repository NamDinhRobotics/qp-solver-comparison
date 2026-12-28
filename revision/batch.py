"""Run small experiments sequentially inside one monitored quiet period."""
import argparse,json,sys,subprocess
from pathlib import Path
def main():
    p=argparse.ArgumentParser()
    p.add_argument('group',choices=['native-smoke','dynamic','dynamic-smoke'])
    p.add_argument('--run',type=int,default=0)
    p.add_argument('--horizons',nargs='+',type=int,default=[10,20,30,40])
    p.add_argument('--out',type=Path,required=True)
    a=p.parse_args()
    a.out.mkdir()
    jobs=[]
    if a.group=='native-smoke':
        for phase in ('sweep','tail-hot','ablate','tail-fast'):
            slot=['--slot','0'] if phase in ('sweep','ablate') else []
            jobs.append((phase,['-m','revision.native','--phase',phase,'--smoke',*slot]))
    else:
        for h in a.horizons:
            for sc in ('baseline','stress','trot'):
                jobs.append((f'{sc}-{h}-{a.run}', ['-m','revision.dynamic',
                             '--horizon',str(h),'--scenario',sc,'--run',str(a.run)]
                             +(['--smoke'] if 'smoke' in a.group else [])))
    (a.out/'plan.json').write_text(json.dumps(jobs,indent=2))
    for name,args in jobs:
        print(name,flush=True)
        subprocess.run([sys.executable,*args,'--out',a.out/name],check=True)

if __name__=='__main__':
    main()
