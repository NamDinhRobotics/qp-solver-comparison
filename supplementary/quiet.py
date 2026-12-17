"""Run one measurement at a time on a quiet Intel Linux laptop, recording exclusions."""
import argparse, csv, fcntl, json, os, signal, subprocess, sys, time
from pathlib import Path
from datetime import datetime,timezone

def now():
    return datetime.now(timezone.utc).isoformat()

def cpuset(s):
    ids=[]
    for item in s.strip().split(','):
        parts=item.split('-')
        ids.extend(range(int(parts[0]), int(parts[-1])+1))
    return set(ids)

def busy(a,b,c):
    delta=b[c][1]-a[c][1]
    return (b[c][0]-a[c][0])/max(1,delta)

def sample():
    m={}
    for l in Path('/proc/stat').read_text().splitlines():
        if l.startswith('cpu'):
            key,*t=l.split()
            v=list(map(int,t[:8]))
            m[key]=(sum(v)-v[3]-v[4],sum(v))
    return m

def gates(total,own,sibling,ac,temp,throttle):
    safe=ac==1 and 0<temp<90000 and throttle==0
    return (safe and temp<80000 and total<0.8 and own<.12 and sibling<.12,
            safe and total-own<1 and sibling<.25)

def stop(p):
    if p.poll() is None:
        try: os.killpg(p.pid,signal.SIGTERM)
        except ProcessLookupError: pass
        try:p.wait(8)
        except subprocess.TimeoutExpired:
            os.killpg(p.pid,signal.SIGKILL)
            p.wait()

def execute(root,cpu,cmd):
    root.mkdir(exist_ok=False)
    sibling_file=Path(f'/sys/devices/system/cpu/cpu{cpu}/topology/thread_siblings_list')
    siblings=cpuset(sibling_file.read_text())-{cpu}
    temp=next(t.with_name('temp') for t in Path('/sys/class/thermal').glob('thermal_zone*/type')
              if t.read_text().strip()=='x86_pkg_temp')
    power=Path('/sys/class/power_supply/AC/online')
    throttle=Path(f'/sys/devices/system/cpu/cpu{cpu}/thermal_throttle/core_throttle_total_time_ms')
    p=None
    log=(root/'load.csv').open('x',buffering=1)
    w=csv.writer(log)
    w.writerow(['utc','phase','cores_busy','cpu_busy','sibling_busy','ac','temp_mC','throttle_ms','quiet','valid'])
    initial=int(throttle.read_text())
    state=dict(cpu=cpu,siblings=sorted(siblings),started=now(),argv=cmd)
    old=sample()
    def observe(phase):
        nonlocal initial,old
        new=sample()
        total=busy(old,new,'cpu')*(len(new)-1)
        own=busy(old,new,'cpu'+str(cpu))
        sibling=max([busy(old,new,'cpu'+str(c)) for c in siblings] or [0.])
        current=int(throttle.read_text())
        values=[total,own,sibling,int(power.read_text()),int(temp.read_text()),current-initial]
        quiet,valid=gates(*values)
        w.writerow([now(),phase,*values,int(quiet),int(valid)])
        initial=current
        old=new
        return quiet,valid
    rc=1
    try:
        wait=0
        print(now(),'waiting for 120 s of quiet',root,flush=True)
        while wait<24:
            time.sleep(5)
            wait=wait+1 if observe('wait')[0] else 0
        print(now(),'starting',root,flush=True)
        state['launch']=now()
        with (root/'console.log').open('x') as console:
            args=['taskset','-c',str(cpu),*cmd,'--out',str(root/'data')]
            p=subprocess.Popen(args,stdout=console,stderr=subprocess.STDOUT,start_new_session=True)
            while True:
                time.sleep(5)
                if not observe('measure')[1]:
                    stop(p)
                    rc=75
                    break
                if p.poll() is not None:
                    rc=p.returncode
                    break
    finally:
        if p is not None: stop(p)
        log.close()
        state.update(ended=now(),exit_code=rc,decision='eligible' if rc==0 else 'excluded')
        (root/'decision.json').write_text(json.dumps(state,indent=2))
        print(now(),state['decision'],root,rc,flush=True)
    return rc

def main():
    ap=argparse.ArgumentParser()
    ap.add_argument('root',type=Path)
    ap.add_argument('group')
    ap.add_argument('run',type=int)
    ap.add_argument('--cpu',type=int,default=int(os.environ.get('QPBENCH_CPUS',4)))
    args=ap.parse_args()
    if args.cpu not in os.sched_getaffinity(0):raise RuntimeError('CPU unavailable')
    if args.run not in range(3):raise ValueError('Bad run')
    for k in ('OMP_NUM_THREADS','OPENBLAS_NUM_THREADS','MKL_NUM_THREADS','VECLIB_MAXIMUM_THREADS','NUMEXPR_NUM_THREADS','BLIS_NUM_THREADS'):
        os.environ[k]='1'
    os.environ.update(PYTHONUNBUFFERED='1',PYTHONDONTWRITEBYTECODE='1')
    lock=Path.home()/'.cache'/'qp-validation-linux.lock'
    lock.parent.mkdir(parents=True,exist_ok=True)
    with lock.open('a') as f:
        fcntl.flock(f,fcntl.LOCK_EX)
        cmd=[sys.executable,'-m','supplementary.'+args.group,'--run',str(args.run)]
        return execute(args.root,args.cpu,cmd)

if __name__=='__main__':
    sys.exit(main())
