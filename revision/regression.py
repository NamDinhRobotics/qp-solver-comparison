"""Local regression suites. Only test fixtures, never published latency measurements."""
import argparse
import json
import os
from pathlib import Path
import re
import subprocess
import sys

def main():
    p=argparse.ArgumentParser()
    p.add_argument('--out',type=Path,required=True)
    p.add_argument('--data',type=Path, help='root of the measured campaign')
    p.add_argument('--summary',type=Path, help='offline replay summary folder')
    a=p.parse_args()
    if not __debug__:
        raise SystemExit('test with assertions enabled')
    os.environ.update(PYTHONDONTWRITEBYTECODE='1',PYTHON=sys.executable)
    for k in ('OPENBLAS_NUM_THREADS','VECLIB_MAXIMUM_THREADS','MKL_NUM_THREADS','BLIS_NUM_THREADS',
              'NUMEXPR_NUM_THREADS','OMP_NUM_THREADS'):
        os.environ[k]='1'
    if a.data:
        from .provenance import plan, trial
        v=plan()
        for key in ('stress','mixed'):
            source=trial(a.data.resolve()/v[key])
            os.environ['RICO_'+key.upper()+'_DATA']=str(source)
        persistent_check=a.data.resolve()/v['persistent_check']
        if persistent_check.is_dir():
            os.environ['RICO_PERSISTENT_CHECK']=str(persistent_check)
    if a.summary:
        os.environ['RICO_ONLINE_SUMMARY']=str(a.summary.resolve()/'online/summary.json')
    a.out.mkdir()
    tests=['.'.join(f.with_suffix('').parts) for f in sorted(Path('revision').rglob('test_*.py'))]
    if not tests:
        raise SystemExit('launch from the project root')
    suites={
        'archive':['bash','tests/run_regression.sh'],
        'validation':[sys.executable,'-B','-m','unittest','discover','-s','supplementary','-t','.', '-v'],
        'revision':[sys.executable,'-B','-m','unittest','-v',*tests]}
    info={}
    ok=True
    for name,cmd in suites.items():
        path=a.out/(name+'.log')
        with path.open('xb') as f:
            rc=subprocess.call(cmd,stdout=f,stderr=subprocess.STDOUT)
        s=path.read_text(errors='replace')
        counts=re.findall(r'^Ran (\d+) tests? in',s,re.MULTILINE)
        skipped=re.findall(r'\(skipped=(\d+)\)',s)
        checks_ok=bool(re.search(r'^OK\s*$',s,re.MULTILINE))
        row={'status':rc,'tests':int(counts[-1]) if counts else 0,
             'skipped':sum(map(int,skipped)),'passed':rc==0 and checks_ok and len(counts)==1 and int(counts[0])>0 and not skipped}
        info[name]=row
        print(name,row,flush=True)
        if not row['passed']:
            ok=False
            print(s[-2000:],flush=True)
    with (a.out/'regressions.json').open('x') as f:
        json.dump(info,f,indent=2)
        f.write('\n')
    return 0 if ok else 2

if __name__=='__main__':
    sys.exit(main())
