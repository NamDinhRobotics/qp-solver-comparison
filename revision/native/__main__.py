"""Collect native results inside an external quiet-machine guard."""
import argparse
from datetime import datetime, timezone
import hashlib
import json
import os
from pathlib import Path
import subprocess
import sys
import tempfile

import numpy as np
from supplementary.common import roster
from .design import (SOLVERS, MODES, PHASES, BITS, ROOT, REPO, digest, require, specs,
                     dtype, inputs, sequence, payload, check_plan, sources)


def now():
    return datetime.now(timezone.utc).isoformat()


def check_build(build):
    meta = json.loads((build/'build.json').read_text())
    binary = build/'rico-native'
    require(digest(binary) == meta['binary'], 'binary hash')
    for name, expected in meta['sources'].items():
        if name == 'eiquadprog-fast.cpp':
            continue  # compiled from pinned dependency, not part of our archive
        path = REPO/'supplementary/structured_solvers/swift.c' if name=='swift.c' else ROOT/name
        require(digest(path) == expected, 'source changed after build: '+name)
    require([v['option'] for v in meta['options']]==list(BITS), 'unexpected preset options')
    return meta, binary


def collect(out, phase, spec, plan, exe, pace):
    n = spec['n']
    hot = phase=='tail-hot'
    print(now(), spec['name'], len(plan), 'calls including initialization and warm-ups', flush=True)
    arrays = inputs(n, spec['seed'], spec['yaw'])
    if hot:
        arrays['g'] = sequence(arrays['q'], len(plan))
    wire = payload(arrays,plan,n,hot)
    sha = hashlib.sha256(wire).hexdigest()
    with tempfile.TemporaryFile(dir=out) as sink, tempfile.TemporaryFile(dir=out) as cadence:
        fd = sink.fileno()
        cmd=[str(exe),str(fd)]
        pass_fds=[fd]
        if pace!='continuous':
            pass_fds.append(cadence.fileno())
            cmd.extend([str(cadence.fileno()),pace])
        subprocess.run(cmd,input=wire,pass_fds=tuple(pass_fds),check=True)
        if pace!='continuous':
            cadence.seek(0)
            schedule=np.fromfile(cadence,dtype='<i8').reshape(-1,3)
            require(schedule.shape==(len(plan),3),'missing schedule')
            arrays['schedule_ns']=schedule
        sink.seek(0)
        rows = np.fromfile(sink,dtype=dtype(n,hot))
        require(sink.read(1)==b'', 'trailing native bytes')
    check_plan(rows,plan)
    path = out/(spec['name']+'.npz')
    with path.open('xb') as f:
        # Avoid a long, unrelated compression load after a 10,000-call block.
        write=np.savez if pace!='continuous' and phase.startswith('tail-') else np.savez_compressed
        write(f, rows=rows, **arrays)
    measured = rows['index']>=0
    result = dict(**spec, file=path.name, sha256=digest(path), input_sha256=sha,
                  calls=len(rows), attempts=int(measured.sum()),
                  successful=int(rows['ok'][measured].sum()))
    print(now(),path.name,'saved',result['successful'],'of',result['attempts'],flush=True)
    return result


def main():
    ap=argparse.ArgumentParser(description=__doc__)
    ap.add_argument('--phase',choices=PHASES,required=True)
    ap.add_argument('--out',type=Path,required=True)
    ap.add_argument('--build',type=Path,default=os.environ.get('RICO_NATIVE_BUILD'))
    ap.add_argument('--run',type=int,default=0)
    ap.add_argument('--slot',type=int)
    paced=os.environ.get('RICO_PACED','0')
    require(paced in ('0','1'),'RICO_PACED must be 0 or 1')
    ap.add_argument('--pace',choices=('continuous','periodic','recovery'),
                    default='periodic' if paced=='1' else 'continuous')
    ap.add_argument('--smoke',action='store_true',help='short diagnostics, never for inference')
    a=ap.parse_args()
    require(a.pace in ('continuous','periodic','recovery'),'unknown cadence')
    require(a.build is not None,'set RICO_NATIVE_BUILD')
    require(sys.byteorder=='little','native protocol requires little endian')
    build, exe = check_build(a.build)
    start_sources=sources()
    plans=list(specs(a.phase,a.run,a.slot,a.smoke))
    require(bool(plans),'no cases')
    info=roster()
    if not a.smoke:
        require(info['platform']=='Linux' and len(info['affinity'])==1, 'pin the Linux process')
    a.out.mkdir()
    state=dict(schema=1,phase=a.phase,run=a.run,slot=a.slot,smoke=a.smoke,created_utc=now(),
               environment=info,sources=start_sources,build=build,solvers=SOLVERS,modes=MODES)
    state['pace']=a.pace
    state['schedule']=dict(clock='steady_clock',wait_included=False,catch_up=False,
                           wbc_min_period_ms=1,mpc_min_period_ms=30,
                           extra_mpc_cooldown_ms=750,mpc_block=100,
                           sweep_and_ablate_min_rest_ms=2,
                           duty_limit_tail=a.pace=='recovery') if a.pace!='continuous' else None
    state['cases']=[collect(a.out,a.phase,spec,plan,exe,a.pace) for spec,plan in plans]
    require(build==check_build(a.build)[0] and sources()==start_sources,'changed sources')
    state['completed_utc']=now()
    with (a.out/'manifest.json').open('x') as f:
        json.dump(state,f,indent=2,allow_nan=False)
        f.write('\n')


if __name__=='__main__':
    main()
