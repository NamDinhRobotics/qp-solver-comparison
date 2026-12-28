"""Recalculate revision results from existing recordings, without starting any timers."""
import argparse
import json
import os
from pathlib import Path
import subprocess
import sys

from .provenance import ROOT, plan, trial, need, verify, read, sha

def write(path,value):
    with path.open('x') as f:
        json.dump(value,f,indent=2,allow_nan=False,sort_keys=True)
        f.write('\n')

def command(*cmd):
    print('Verifying',' '.join(str(t) for t in cmd[:3]),flush=True)
    subprocess.run([sys.executable,'-B',*map(str,cmd)],check=True,cwd=ROOT.parent)

def run(module,*args):
    command('-m','revision.'+module,*args)

def by_job(data,labels):
    jobs={}
    for label in labels:
        base=trial(data/label)
        entries=read(base/'plan.json')
        for name,args in entries:
            need(Path(name).name==name and name not in jobs,'invalid or duplicate replay job')
            task,h,seed=name.split('-')
            need(args==['-m','revision.dynamic','--horizon',h,'--scenario',task,'--run',seed],
                 'bad replay command')
            jobs[name]=base/name
    expected=[f'{s}-{n}-{i}' for i in (0,1,2) for n in (10,20,30,40)
              for s in ('baseline','stress','trot')]
    need(sorted(jobs)==sorted(expected),'36 complete dynamic jobs required')
    return [jobs[k] for k in expected]

def record_checksums(folder):
    files=sorted(p for p in folder.rglob('*') if p.is_file())
    with (folder/'SHA256SUMS').open('x') as f:
        for p in files:
            f.write(sha(p)+'  '+p.relative_to(folder).as_posix()+'\n')

def check_folder(root):
    expected={}
    for line in (root/'SHA256SUMS').read_text().splitlines():
        s,p=line.split('  ',1)
        need(not Path(p).is_absolute() and '..' not in Path(p).parts and p not in expected,'path in sums')
        expected[p]=s
    actual={p.relative_to(root).as_posix():sha(p) for p in root.rglob('*')
            if p.is_file() and p!=root/'SHA256SUMS'}
    need(actual==expected,'summary checksums or file set mismatch')

def raw_checksums(data):
    from .bundle import sources, index, digest
    lines=[]
    for name,p in sorted(index(sources(data)).items()):
        with p.open('rb') as f:
            lines.append(digest(f)+'  '+name+'\n')
    return ''.join(lines).encode('ascii')


def check_feedback(data,summary):
    closed=data/plan()['closed']
    base=closed/'manifest.json'
    companion=read(summary/'inner-feedback/manifest.json')
    need(sha(base)==companion['base_manifest'],'standing history differs from the paired analysis')
    expected=read(base)['files']
    need(set(expected)=={'summary.json','replays.npz','episodes.csv'},'standing history file list')
    for name,ref in expected.items():
        need(sha(closed/name)==ref,'standing history digest '+name)


def replay(data,out,portable=False,new_recording=False):
    scheme=plan()
    out.mkdir()
    def selected(key):
        return trial(data/scheme[key])
    def group(key):
        return [data/name for name in scheme[key]]
    write(out/'monitor.json',verify(data,scheme))
    before=raw_checksums(data)
    run('check_legacy','--out',out/'legacy.json')
    # Reference and KKT computations use the stored matrices, even without a local URDF.
    for key in ('accuracy','stress'):
        run('verify_qps',selected(key),'--out',out/(key+'.json'))
    run('mixed','--stress-data',selected('stress'),'--verify',selected('mixed'),'--out',out/'mixed.json')
    run('supervisor','--stress-data',selected('stress'),'--stream',selected('mixed'),'--out',out/'supervisor.json')
    run('contact','--stress-data',selected('stress'),'--out',out/'contact.json')
    run('audit_polygon','--stress-data',selected('stress'),'--verify',selected('polygon'),'--out',out/'polygon.json')
    run('agreement','--data',data,'--accuracy',out/'accuracy.json','--out',out/'agreement.json')
    if not new_recording:
        run('snapshot_claims','--summary',out,'--out',out/'snapshot_claims.json')
    write(out/'scope.json',dict(new_recording=new_recording,
          enforced_published_counts=not new_recording,portable=portable))
    p=group('prox')
    command('revision/prox/audit.py',*p[:2],'--scalar',*p[2:],'--out',out/'prox')
    closed=data/scheme['closed']
    run('closed_loop','--verify',closed)
    run('actuation','--out',out/'actuation.json')
    run('inner_feedback','--base',closed,'--verify',data/scheme['inner'],'--out',out/'inner-feedback')
    run('closed_loop.periodic','--input',closed,'--out',out/'periodic.json')
    run('closed_loop.periodic','--input',closed,'--verify',out/'periodic.json')
    run('gpu_orders','--data',data,'--out',out/'gpu')
    for name in ('cuda','warp'):
        with (out/(name+'.json')).open('xb') as f:
            f.write((out/'gpu'/(name+'-1.json')).read_bytes())
    run('cadence','--verify',*group('cadence'),'--out',out/'cadence')
    cpus=','.join(k+'='+str(scheme['cpu'][k]) for k in ('sweep','ablate','tails'))
    first,*repeats=group('sweep')
    run('native.analyze',first,*group('ablate'),*group('tails'),'--cpu-map',cpus,
        '--complete','--out',out/'native')
    for i,r in enumerate(repeats,1):
        run('native.analyze',r,'--out',out/f'repeat-{i}')
    run('rotations',out/'native',out/'repeat-1',out/'repeat-2','--out',out/'rotations.json')
    jobs=by_job(data,scheme['dynamic'])
    run('dynamic.analyze',*jobs,'--out',out/'dynamic',*(['--portable'] if portable else []))
    d=read(out/'dynamic/summary.json')
    need(d['complete'] and d['all_guards_verified'],'unverified dynamic campaign')
    need(d['versions']['affinity']==[scheme['cpu']['dynamic']],'dynamic core')
    run('auxiliary','--ablate',group('ablate')[0],'--verify',selected('auxiliary'),
        '--out',out/'auxiliary')
    run('roster.audit',*group('roster'),'--out',out/'roster',*(['--portable'] if portable else []))
    need(read(out/'roster/summary.json')['complete'],'incomplete comparison of all solvers')
    run('persistent.audit',*group('persistent'),'--out',out/'persistent')
    need(read(out/'persistent/summary.json')['complete'],'incomplete native feedback comparison')
    run('online.analyze',*group('online'),'--out',out/'online')
    need(read(out/'online/summary.json')['eligible'],'feedback campaign incomplete')
    run('closed_loop.force_check','--data',data,'--out',out/'force_check.json')
    need(read(out/'force_check.json')['eligible'],'incomplete contact-force diagnostic')
    run('recovery.audit',*group('recovery'),'--primary',*group('dynamic'),'--out',out/'recovery',
        *(['--portable'] if portable else []))
    need(read(out/'recovery/summary.json')['combined_timing'],'recovery campaign incomplete')
    need(raw_checksums(data)==before,'input files changed during replay')
    with (out/'raw_SHA256SUMS').open('xb') as f:
        f.write(before)
    record_checksums(out)

def render(data,summary,out):
    """Build the data-driven plots and tables using previously verified summaries."""
    check_folder(summary)
    check_feedback(data,summary)
    out.mkdir()
    if not read(summary/'scope.json')['new_recording']:
        run('article_checks','--summary',summary,'--data',data,'--out',out/'article_checks.csv')
    run('tables','--summary',summary,'--out',out/'tables')
    for family in ('native','dynamic','online','recovery','roster'):
        run(family+'.tables',summary/family/'summary.json','--out',out/family)
        for src in sorted((out/family).glob('*.tex')):
            with (out/'tables'/src.name).open('xb') as f:
                f.write(src.read_bytes())
    run('roster.latencies',summary/'roster','--out',out/'roster-times')
    latency='roster-latencies.tex'
    with (out/'tables'/latency).open('xb') as f:
        f.write((out/'roster-times'/latency).read_bytes())
    run('figures','--summary',summary,'--data',data,'--out',out/'figures')
    record_checksums(out)

def main():
    if not __debug__:
        raise SystemExit('Python assertions must be enabled')
    ap=argparse.ArgumentParser(description=__doc__)
    ap.add_argument('--data',type=Path,required=True,help='folder with accepted guard directories')
    ap.add_argument('--out',type=Path,required=True,help='a new results folder')
    ap.add_argument('--summary',type=Path,help='skip raw audit, use a previous summary for typesetting')
    ap.add_argument('--portable',action='store_true',help='allow numerical rather than exact trajectory regeneration')
    ap.add_argument('--new-recording',action='store_true',
                    help='analyze a remeasurement without imposing published outcomes on new clocks')
    ap.add_argument('--analysis-only',action='store_true')
    a=ap.parse_args()
    if a.summary and (a.analysis_only or a.portable or a.new_recording):
        ap.error('use --summary only for rendering')
    base=a.data.resolve(strict=True)
    output=a.out.resolve()
    if a.summary:
        summary=a.summary.resolve(strict=True)
        need(not output.is_relative_to(summary),'keep generated outputs outside the summary')
        check_folder(summary)
    need(not output.is_relative_to(base),'keep generated outputs outside the inputs')
    for k in ('OPENBLAS_NUM_THREADS','OMP_NUM_THREADS','MKL_NUM_THREADS','BLIS_NUM_THREADS',
              'NUMEXPR_NUM_THREADS','VECLIB_MAXIMUM_THREADS'):
        os.environ[k]='1'
    os.environ.update(PYTHONDONTWRITEBYTECODE='1',MPLBACKEND='Agg')
    output.mkdir()
    if not a.summary:
        summary=output/'summary'
        replay(base,summary,a.portable,a.new_recording)
    if not a.analysis_only:
        render(base,summary,output/'article')
    print('Completed',output)

if __name__=='__main__':
    main()
