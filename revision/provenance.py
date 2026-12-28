"""Validate the set of recording sources used by each selected guard.

The guard logged the full working tree under revision/, including unrelated
experiments and tests still being written. Check only files on the recording
and build path here. Module-specific checks separately cover dependencies,
binary digests, matrix identities and generated variant sources.
"""
import argparse
import hashlib
import json
from pathlib import Path
import re
from .check_guard import campaign

ROOT=Path(__file__).resolve().parent
PLAN=ROOT/'campaign.json'
RAW=('stress','accuracy','mixed','polygon','cuda','warp','sweep','ablate','tails','cadence','dynamic','online','recovery',
     'auxiliary','roster','persistent')
NATIVE=['native/'+v for v in ('__init__.py','__main__.py','design.py','build.sh','forms.hpp','hot.hpp',
        'interface.hpp','main.cpp','piqp_dense.cpp','piqp_sparse.cpp','solvers.cpp','swift.cpp')]
CUDA=['audit_qps.py','cuda/__init__.py','cuda/__main__.py','cuda/wbc.cu','cuda/build.sh']
SOURCES=dict(stress=['audit_qps.py'],accuracy=['audit_qps.py'],mixed=['audit_qps.py','mixed.py'],
             polygon=['audit_qps.py','polygon.py','contact.py'],
             sweep=NATIVE,ablate=NATIVE,tails=NATIVE,cadence=NATIVE+['cadence.py'],
             cuda=CUDA,warp=CUDA+['cuda/audit.py','warp/__init__.py','warp/__main__.py',
                                  'warp/generate.py','warp/build.sh','warp/kernel.inc'],
             online=['online/__init__.py','online/__main__.py','online/record.py','closed_loop/model.py'],
             recovery=['recovery/__init__.py','recovery/__main__.py','recovery/record.py','recovery/protocol.py',
                       'dynamic/sequence.py','dynamic/scoring.py','dynamic/audit.py'],
             auxiliary=['auxiliary/'+f for f in ['__main__.py','build.py','build.sh','probe.cpp']]+
                        ['native/solvers.cpp','native/design.py','native/quality.py'],
             roster=['roster/'+f for f in ('__init__.py','__main__.py','design.py','record.py',
                    'adapters.py','bridge.py','bridge.cpp','build.sh','structured.sh')]+
                    ['native/solvers.cpp','native/interface.hpp','native/hot.hpp'],
             persistent=['persistent/__init__.py','persistent/__main__.py','persistent/record.py',
                         'online/record.py','closed_loop/model.py','dynamic/adapters.py'],
             dynamic=['batch.py']+['dynamic/'+n for n in
                      ['__init__.py','adapters.py','scoring.py','sequence.py','__main__.py']])
ENTRY=dict(stress='audit_qps',accuracy='audit_qps',mixed='mixed',polygon='polygon',cuda='cuda',warp='warp',
           sweep='native',ablate='native',tails='native',cadence='cadence',dynamic='batch',online='online',
           recovery='recovery',auxiliary='auxiliary',roster='roster',persistent='persistent')

def need(ok,msg):
    if not ok:
        raise ValueError(msg)

def sha(p):
    return hashlib.sha256(p.read_bytes()).hexdigest()

def read(path):
    return json.loads(path.read_text())

def plan(path=PLAN):
    v=read(path)
    need(v['schema']==1,'unknown plan')
    names=sum((items(v[k]) for k in RAW+('closed','prox','inner','persistent_check','roster_check')),[])
    need(all(re.fullmatch('[a-z0-9-]+',s) for s in names) and len(names)==len(set(names)),
         'invalid or repeated recording names')
    return v

def items(xs):
    return xs if type(xs)==list else [xs]

def trial(root):
    identifier=(root/'accepted.txt').read_text().strip()
    need(re.fullmatch('try-[0-9]{2}',identifier),'trial label')
    return root/identifier/'data'

def check_invocation(root, job, scheme):
    argv=read(trial(root).parent/'decision.json')['argv']
    need(argv.count('-m')==1,'ambiguous command')
    idx=argv.index('-m')
    need(argv[idx+1]=='revision.'+job.module, 'wrong module '+job.name)
    args=argv[idx+2:]
    if job.group=='sweep' and args==['--phase','sweep']:
        args+=['--run','0']
    expected=list(job.args)
    need(len(args)==len(expected), 'option count '+job.name)
    for actual,target in zip(args,expected,strict=True):
        if target=='@stress':
            p=Path(actual)
            need(len(p.parts)>=3 and p.name=='data' and p.parent.parent.name in items(scheme['stress'])
                 and re.fullmatch('try-[0-9]{2}',p.parent.name),'wrong stress source')
        elif target=='@ablate':
            need(Path(actual).name in scheme['ablate'],'wrong ablation source')
        elif target=='@probe':
            need(Path(actual).name and not actual.startswith('-'), 'missing trace build')
        else:
            need(actual==target,'unexpected argument for '+job.name+': '+actual)


def recording_sources(root,key):
    meta=read(trial(root).parent/'decision.json')
    entry='revision.'+ENTRY[key]
    need(entry in meta['argv'] and '-m' in meta['argv'],'unexpected entry point')
    files=['__init__.py','guard.py']+SOURCES[key]
    found={}
    for f in files:
        expected=meta['source'].get('revision/'+f)
        candidates=[ROOT/f]
        if key=='stress':
            candidates.append(ROOT/'recording_sources/stress-01'/(f+'.txt'))
        if key in ('accuracy','mixed'):
            candidates.append(ROOT/'recording_sources/accuracy-02'/(f+'.txt'))
        same=[p for p in candidates if p.is_file() and sha(p)==expected]
        need(same,f'{root.name}: source mismatch for {f}')
        found[f]=str(same[0].relative_to(ROOT))
    return found

def verify(data,scheme):
    if not __debug__:
        raise RuntimeError('must run with assertions')
    from .collect import jobs
    ordered={j.name:j for j in jobs(plan())}
    pairs=[(k,data/s) for k in RAW for s in items(scheme[k])]
    report=campaign([p for k,p in pairs])
    times={r['folder']:r for r in report['runs']}
    out={}
    for key,d in pairs:
        v=times[d.name]
        check_invocation(d,ordered[d.name],scheme)
        expected=scheme['cpu'].get(key,scheme['cpu']['main'])
        need(v['cpu']==expected and v['gpu']==(key in ('cuda','warp')), 'affinity or GPU guard')
        need(v['paced']==('0' if key in ('stress','cadence','auxiliary') else '1'), 'release setting')
        out[d.name]=recording_sources(d,key)
    report.update(sources=out)
    return report

if __name__=='__main__':
    parser=argparse.ArgumentParser()
    parser.add_argument('data',type=Path)
    parser.add_argument('--out',type=Path,required=True)
    a=parser.parse_args()
    report=verify(a.data,plan())
    with a.out.open('x') as f:
        json.dump(report,f,indent=2,allow_nan=False)
        f.write('\n')
    print(report['count'],'guarded blocks and',report['samples'],'samples checked')
