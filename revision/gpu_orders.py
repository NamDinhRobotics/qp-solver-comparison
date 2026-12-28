"""Audit paired native GPU implementations, controls and order sensitivity."""
import argparse
import csv
from pathlib import Path
import statistics
import numpy as np

from . import check_guard
from .provenance import plan, trial, need, read, sha
from .replay import write, record_checksums
from .cuda import audit as block
from .cuda.__main__ import NAMES, MODES, SIZES
from .warp import audit as warp

def comparisons(paired):
    for k in NAMES:
        p=paired['rows'][k]
        yield from p['single'].values()
        for b in p['batches'].values():
            yield from b.values()

def check_pair(a,b):
    v=b['paired']
    need(v['includes_warmups'] and v['input_bytes_and_order_match'] and
         v['baseline_binary']==a['binary'] and v['baseline_source']==a['source'],'unpaired builds')
    rows=list(comparisons(v))
    n=sum(r['n'] for r in rows)
    need(n==3*(10050*3+105*sum(SIZES)*2),'incomplete comparisons')
    return dict(compared=n,maximum_dx=max(r['max_dx'] for r in rows),
                bitwise_equal=sum(r['bitwise_equal'] for r in rows),
                **{key:sum(r[key] for r in rows)
                   for key in ('code_mismatches','round_mismatches','dx_gt_1e_minus7')})

def scan(folder,doc):
    need((doc['count'],doc['warm'])==(10000,50),'number of calls')
    rows={}
    for name in NAMES:
        result=doc['rows'][name]
        with (folder/(name+'.raw')).open('rb') as f:
            saved=np.fromfile(f,dtype=block.SINGLE,count=10050*6).reshape(10050,6)
        sorted_rows=np.take_along_axis(saved,np.argsort(saved['method'],axis=1),axis=1)[50:]
        row={}
        for i,m in enumerate(MODES):
            times=sorted_rows[:,i]['ns']
            r=result['single'][m]
            need(len(times)==r['n']==10000 and
                 abs(np.median(times)-r['median_us']*1000)<1.e-5 and
                 abs(max(times)-r['max_us']*1000)<1.e-5,'single statistic')
            row[m]=dict(median_us=r['median_us'],p99_us=r['p99_us'],max_us=r['max_us'],
                        over_1ms=int((times>1000000).sum()))
            if i<3:
                need(r['good']==r['n'] and r['warm_good']==50 and r['code_errors']==0 and
                     max(r['abs_kkt_max'])<=1.e-6,'single quality')
                row[m].update(max_kkt=max(r['abs_kkt_max']), rounds=r['rounds'],
                              max_dx_host=r['max_dx_host'])
        row['batches']={}
        for k in SIZES:
            x=result['batches'][str(k)]
            for m in MODES[:2]:
                r=x[m]
                need(r['n']==100 and r['good']==100*k and r['warm_good']==5*k and
                     max(r['abs_kkt_max'])<=1.e-6 and r['max_dx_single']<=1.e-7,'batch quality')
            cpu=x['host']['median_us']
            gpu=x['resident']['median_us']
            row['batches'][str(k)]=dict(host_us=cpu,resident_us=gpu,ratio=cpu/gpu,
                max_kkt=max(max(xx['abs_kkt_max']) for xx in x.values()))
        rows[name]=row
    return rows

def limits(values):
    return [min(values),statistics.median(values),max(values)]

def ranges(runs):
    result={}
    for key in ('cuda','warp'):
        result[key]={}
        for name in NAMES:
            r=[b['results'][name] for b in runs if b['method']==key]
            result[key][name]=dict(
                medians_us={m:limits([x[m]['median_us'] for x in r]) for m in MODES},
                worst_us={m:max(x[m]['max_us'] for x in r) for m in MODES[:3]},
                late={m:[x[m]['over_1ms'] for x in r] for m in MODES[:3]},
                cpu_over_gpu=limits([x['host']['median_us']/x['resident']['median_us'] for x in r]),
                batches={str(k):limits([x['batches'][str(k)]['ratio'] for x in r]) for k in SIZES})
    return result

def publish(out,runs):
    with (out/'orders.csv').open('x',newline='') as f:
        w=csv.writer(f)
        w.writerow(['pair','method','case','CPU_us','resident_us','p99_us','max_us','over_1ms',
                    'reload_us','launch_us','symmetric_us','primal_us',
                    *('host_over_resident_B'+str(k) for k in SIZES)])
        for b in runs:
            for case,row in b['results'].items():
                r=row['resident']
                w.writerow([b['pair'],b['method'],case,row['host']['median_us'],
                            r['median_us'],r['p99_us'],r['max_us'],r['over_1ms'],
                            *(row[m]['median_us'] for m in MODES[2:]),
                            *(row['batches'][str(k)]['ratio'] for k in SIZES)])

def audit(root,out,partial=False):
    cfg=plan()
    need(len(cfg['cuda'])==len(cfg['warp'])==4,'planned pairs')
    runs=[]
    paired=[]
    identities={}
    last=''
    out.mkdir()
    for i,(a,b) in enumerate(zip(cfg['cuda'],cfg['warp'],strict=True)):
        if partial and any(not (root/n/'accepted.txt').is_file() for n in (a,b)):
            continue
        guard=check_guard.campaign([root/a,root/b])
        timing=guard['runs']
        need([r['folder'] for r in timing]==([a,b] if i%2==0 else [b,a]) and
             all(r['gpu'] and r['cpu']==4 for r in timing) and timing[0]['launch']>last,
             'implementation order or device monitoring')
        last=timing[1]['end']
        docs={}
        for key,name in [('cuda',a),('warp',b)]:
            folder=trial(root/name)
            meta=read(folder/'design.json')
            if key in identities:
                need(meta==identities[key],'build identity changed')
                for case in NAMES:
                    warp.compare_arrays(first,folder,case)
            else:
                identities[key]=meta
                if key=='cuda':
                    first=folder
            doc=block.verify(folder) if key=='cuda' else warp.verify(folder,trial(root/a))
            docs[key]=doc
            write(out/f'{key}-{i+1}.json',doc)
            runs.append(dict(pair=i+1,method=key,guard=name,
                             receipt=sha(folder/'receipt.json'),results=scan(folder,doc)))
        paired.append(check_pair(docs['cuda'],docs['warp']))
    need(paired and (partial or len(paired)==4),'incomplete GPU study')
    result=dict(complete=not partial,order=[r['guard'] for r in sorted(
                runs,key=lambda r:read(trial(root/r['guard']).parent/'decision.json')['launch'])],
                pairs=paired,runs=runs,ranges=ranges(runs))
    write(out/'summary.json',result)
    publish(out,runs)
    record_checksums(out)
    print('GPU pairs:',len(paired),'maximum difference',max(c['maximum_dx'] for c in paired))
    return result

if __name__=='__main__':
    ap=argparse.ArgumentParser(description=__doc__)
    ap.add_argument('--data',type=Path,required=True)
    ap.add_argument('--out',type=Path,required=True)
    ap.add_argument('--partial',action='store_true')
    args=ap.parse_args()
    need(__debug__,'enable assertions')
    audit(args.data,args.out,args.partial)
