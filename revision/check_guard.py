"""Independently check the eligibility decisions and non-overlap of Linux runs."""
from datetime import datetime
import argparse
import csv
import json
from pathlib import Path
import re

def t(x):
    return datetime.fromisoformat(x).timestamp()

def valid(row,wait):
    total,own,sib=[float(row[s]) for s in ('cores_busy','cpu_busy','sibling_busy')]
    temp=int(row['temp_mC'])
    common=(int(row['ac'])==1 and int(row['throttle_ms'])==0 and int(row['external_gpu'])==0
            and 0<temp<90000 and 0<=own<=1 and 0<=sib<=1)
    if wait:
        return common and total<.8 and max(own,sib)<.12 and temp<80000
    return common and total-own<1 and sib<.25

def verify(root):
    d=(root/'accepted.txt').read_text().strip()
    if not re.fullmatch('try-[0-9]{2}',d):
        raise ValueError('Invalid trial label')
    f=root/d
    meta=json.loads((f/'decision.json').read_text())
    start=json.loads((f/'begin.json').read_text())
    assert meta['exit_code']==0 and meta['state']=='eligible' and start['state']=='waiting'
    assert all(k=='state' or meta[k]==v for k,v in start.items())
    assert meta['governor']=='powersave'
    assert meta['cpu'] in (4,12) and meta['siblings']==({4:[5],12:[]}[meta['cpu']])
    assert (f/'data').is_dir()
    with (f/'load.csv').open() as log:
        rows=list(csv.DictReader(log))
    w=[r for r in rows if r['phase']=='wait']
    m=[r for r in rows if r['phase']=='measure']
    assert w+m==rows and len(w)>=24 and m
    assert all(valid(r,True) and int(r['quiet'])==1 for r in w[-24:])
    assert all(valid(r,False) and int(r['valid'])==1 for r in m)
    times=[t(meta['started'])]+[t(r['utc']) for r in rows]
    gaps=[b-a for a,b in zip(times,times[1:])]
    assert min(gaps)>4.95 and max(gaps)<8
    a,b=t(meta['launch']),t(meta['ended'])
    assert t(w[-1]['utc'])<=a<=t(m[0]['utc']) and t(m[-1]['utc'])<=b
    assert a-t(meta['started'])>=120 and a-times[len(w)-24]>=119.9
    assert all(len(s)==64 and re.fullmatch('[0-9a-f]+',s) for s in meta['source'].values())
    hz=[int(r['cpu_kHz']) for r in m]
    return dict(folder=root.name,trial=d,launch=meta['launch'],end=meta['ended'],
            cpu=meta['cpu'],governor=meta['governor'],gpu=meta['gpu_monitor'],paced=meta.get('paced','0'),
            waiting_s=a-t(meta['started']),nwait=len(w),n=len(m),max_gap_s=max(gaps),
            peak_temp_C=max(int(r['temp_mC'])/1000 for r in m),
            max_other_cores=max(float(r['cores_busy'])-float(r['cpu_busy']) for r in m),
            max_sibling=max(float(r['sibling_busy']) for r in m),frequency_kHz=[min(hz),max(hz)])

def campaign(roots):
    checks=sorted([verify(r) for r in roots],key=lambda c:c['launch'])
    assert all(t(x['end'])<t(y['launch']) for x,y in zip(checks,checks[1:]))
    return dict(runs=checks,count=len(checks),samples=sum(c['n'] for c in checks),
                frequency_kHz=[min(c['frequency_kHz'][0] for c in checks),
                               max(c['frequency_kHz'][1] for c in checks)],
                max_temperature_C=max(c['peak_temp_C'] for c in checks),
                max_other_cores=max(c['max_other_cores'] for c in checks),
                max_sibling=max(c['max_sibling'] for c in checks))

if __name__=='__main__':
    p=argparse.ArgumentParser()
    p.add_argument('roots',type=Path,nargs='+')
    p.add_argument('--out',type=Path)
    a=p.parse_args()
    result=campaign(a.roots)
    if a.out:
        with a.out.open('x') as f:
            json.dump(result,f,indent=2,allow_nan=False)
            f.write('\n')
    print({k:v for k,v in result.items() if k!='runs'})
