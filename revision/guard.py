"""Exclusive Linux measurement gate. A failed or contaminated block is never reused."""
import argparse
import csv
import fcntl
import hashlib
import json
import os
import platform
import subprocess
import sys
import time
from pathlib import Path
from supplementary.quiet import busy, cpuset, gates, now, sample, stop

THREADS = ('OMP_NUM_THREADS','OPENBLAS_NUM_THREADS','MKL_NUM_THREADS',
           'VECLIB_MAXIMUM_THREADS','NUMEXPR_NUM_THREADS','BLIS_NUM_THREADS')


def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def other_compute(own_pid):
    """Number of active NVIDIA compute contexts outside our process group."""
    q = subprocess.check_output(['nvidia-smi','--query-compute-apps=pid',
                                 '--format=csv,noheader,nounits'], text=True, timeout=5)
    other = 0
    for line in q.splitlines():
        if not line.strip():
            continue
        try:
            if os.getpgid(int(line)) != own_pid:
                other += 1
        except ProcessLookupError:
            pass
    return other


def run(folder, command, cpu, gpu):
    if cpu not in os.sched_getaffinity(0):
        raise RuntimeError("Requested CPU unavailable")
    target=Path(f'/sys/devices/system/cpu/cpu{cpu}')
    siblings=sorted(cpuset((target/'topology/thread_siblings_list').read_text())-{cpu})
    power=Path('/sys/class/power_supply/AC/online')
    temp=next(t.with_name('temp') for t in Path('/sys/class/thermal').glob('thermal_zone*/type')
              if t.read_text().strip()=='x86_pkg_temp')
    throttle=target/'thermal_throttle/core_throttle_total_time_ms'
    freq=target/'cpufreq/scaling_cur_freq'
    gov=target/'cpufreq/scaling_governor'
    governor=gov.read_text().strip()
    folder.mkdir(exist_ok=False)
    rel=lambda p: str(p).replace(str(Path.home()),'~')
    source_files=[p for p in Path('revision').rglob('*') if p.is_file()
                  and not any(part.startswith('.') for part in p.parts)
                  and p.suffix in ('.py','.cpp','.hpp','.h','.c','.cu','.sh','.inc')]
    info=dict(started=now(),cpu=cpu,siblings=siblings,governor=governor,
              kernel=platform.release(),python=platform.python_version(),
              argv=[rel(v) for v in command],gpu_monitor=gpu,paced=os.getenv('RICO_PACED','0'),
              source={str(p):sha(p) for p in sorted(source_files)},
              state='waiting')
    (folder/'begin.json').write_text(json.dumps(info,indent=2))
    last=sample()
    before=int(throttle.read_text())
    proc=None
    with (folder/'load.csv').open('x',buffering=1) as log:
        w=csv.writer(log)
        w.writerow(['utc','phase','cores_busy','cpu_busy','sibling_busy','ac','temp_mC',
                    'throttle_ms','cpu_kHz','external_gpu','quiet','valid'])
        def observe(phase):
            nonlocal before,last
            current=sample()
            total=busy(last,current,'cpu')*(len(current)-1)
            own=busy(last,current,'cpu'+str(cpu))
            sibling=max([busy(last,current,'cpu'+str(c)) for c in siblings] or [0.])
            th=int(throttle.read_text())
            values=[total,own,sibling,int(power.read_text()),int(temp.read_text()),th-before]
            q,ok=gates(*values)
            external=other_compute(proc.pid if proc else None) if gpu else 0
            common=external==0 and governor==gov.read_text().strip()
            q,ok=q and common,ok and common
            w.writerow([now(),phase,*values,int(freq.read_text()),external,int(q),int(ok)])
            last,before=current,th
            return q,ok
        rc=1
        try:
            print(now(), 'waiting for 120 s quiet',folder,flush=True)
            streak=0
            while streak<24:
                time.sleep(5)
                streak=streak+1 if observe('wait')[0] else 0
            info['launch']=now()
            print(now(),'launch',folder,flush=True)
            args=['taskset','-c',str(cpu),*command,'--out',str(folder/'data')]
            with (folder/'console.log').open('x') as out:
                proc=subprocess.Popen(args,stdout=out,stderr=subprocess.STDOUT,start_new_session=True)
                while True:
                    time.sleep(5)
                    if not observe('measure')[1]:
                        stop(proc)
                        rc=75
                        break
                    if proc.poll() is not None:
                        rc=proc.returncode
                        break
        finally:
            if proc is not None:
                stop(proc)
            info.update(ended=now(),exit_code=rc,state='eligible' if rc==0 else 'excluded')
            (folder/'decision.json').write_text(json.dumps(info,indent=2)+'\n')
            print(now(),info['state'],folder,rc,flush=True)
    return rc


def main():
    parser=argparse.ArgumentParser()
    parser.add_argument('--cpu',type=int,default=int(os.getenv('QPBENCH_CPUS','4')))
    parser.add_argument('--gpu',action='store_true',help='also check for external CUDA processes')
    parser.add_argument('--attempts',type=int,default=8)
    parser.add_argument('folder',type=Path)
    parser.add_argument('command',nargs=argparse.REMAINDER)
    args=parser.parse_args()
    if not args.command or '--out' in args.command or args.attempts<1:
        parser.error("supply a recording command accepting --out (added by the guard)")
    if not Path('revision/guard.py').exists():
        raise SystemExit("Launch from the root of the repository")
    for k in THREADS:
        os.environ[k]='1'
    os.environ.update(PYTHONUNBUFFERED='1',PYTHONDONTWRITEBYTECODE='1')
    root=args.folder.absolute()
    root.mkdir(exist_ok=False)
    lock=Path.home()/'.cache'/'qp-validation-linux.lock'
    lock.parent.mkdir(parents=True,exist_ok=True)
    with lock.open('a') as f:
        fcntl.flock(f,fcntl.LOCK_EX)
        for attempt in range(1,args.attempts+1):
            trial=root/f'try-{attempt:02d}'
            rc=run(trial,args.command,args.cpu,args.gpu)
            if rc==0:
                (root/'accepted.txt').write_text(trial.name+'\n')
            if rc!=75:
                return rc
    return 75


if __name__=='__main__':
    sys.exit(main())
