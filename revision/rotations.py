"""Pair fresh native sweeps by the same inputs. Keep all three randomized orders visible."""
import argparse
import csv
from hashlib import sha256
import json
from pathlib import Path
import statistics as st

MODES=('prepared','cached','rebuild')
GRID=(*range(8,25),30,40)
POOLS=('piqp_only','before','after')
SCREENS=('primary','plus_0p01N','shifted_cost')

def require(ok,message):
    if not ok:
        raise ValueError(message)

def get(root):
    sums={k:s for s,k in (line.split() for line in (root/'SHA256SUMS').read_text().splitlines())}
    for name in ('summary.json','cases.json','crossover.csv','solver_cells.csv'):
        require(sha256((root/name).read_bytes()).hexdigest()==sums[name],'recompute the native analysis')
    summary=json.loads((root/'summary.json').read_text())
    require(not summary['smoke'] and summary['pace']=='periodic','wrong schedule')
    recs=[r for r in summary['recordings'] if r['phase']=='sweep']
    require(len(recs)>0,'no sweep')
    identity={(r['binary'],r['guard']['cpu'],r['guard']['governor'],r['run']) for r in recs}
    require(len(identity)==1 and all(r['guard']['state']=='eligible' for r in recs),'mixed sweeps')
    s=summary['counts']['sweep']
    require(s['prelude_calls']==2484 and s['measured']==6210,'incomplete sweep')
    cases=json.loads((root/'cases.json').read_text())['sweep']
    markers=[(c['n'],c['seed'],c['yaw']) for c in cases]
    require(len(markers)==len(set(markers))==69,'problem coverage')
    with (root/'crossover.csv').open() as f:
        allrows=list(csv.DictReader(f))
    rows={(r['mode'],r['pool'],r['screen'],int(r['n'])):r for r in allrows
          if r['alternate_yaw']=='False'}
    require(len(rows)==len(MODES)*len(POOLS)*len(SCREENS)*len(GRID),'curve coverage')
    with (root/'solver_cells.csv').open() as f:
        cells=[r for r in csv.DictReader(f) if float(r['yaw'])==0.]
    lookup={(r['mode'],r['method'],int(r['n']),int(r['seed'])):r for r in cells}
    require(len(lookup)==len(cells)==19*3*6*3,'solver coverage')
    return dict(identity=next(iter(identity)),markers=markers,rows=rows,counts=s,
                cells=lookup,source=sums['summary.json'])

def crossings(values):
    """No interpolation, no linking across an unsupported or tied point."""
    return [[a,b] for a,b in zip(GRID,GRID[1:]) if values[a] is not None and
            values[b] is not None and (values[a]-1.)*(values[b]-1.)<0.]

def compare(roots):
    require(len(roots)==3,'supply runs 0,1,2')
    records=[get(p) for p in roots]
    require([r['identity'][3] for r in records]==[0,1,2],'require different predeclared run orders')
    require(len({r['identity'][:3] for r in records})==1,'mixed builds or CPUs')
    require(all(set(r['markers'])==set(records[0]['markers']) for r in records),'different inputs')
    require(len({tuple(r['markers']) for r in records})==3,'identical case ordering')
    require(len({r['source'] for r in records})==3,'duplicate inputs')
    results=[]
    for mode in MODES:
        for pool in POOLS:
            for screen in SCREENS:
                curves=[]
                for r in records:
                    rows={n:r['rows'][mode,pool,screen,n] for n in GRID}
                    values={n:float(x['sparse_over_condensed']) if int(x['paired'])==3 else None
                            for n,x in rows.items()}
                    curves.append(dict(run=r['identity'][3],crossings=crossings(values),ratios=values,
                         ties=[n for n,v in values.items() if v==1.],
                         incomplete=[n for n,v in values.items() if v is None]))
                full={n:[c['ratios'][n] for c in curves] for n in GRID}
                medians={n:st.median(ys) if None not in ys else None for n,ys in full.items()}
                results.append(dict(mode=mode,pool=pool,screen=screen,orders=curves,
                        median_of_run_medians=medians,
                        median_crossings=crossings(medians),
                        reversals=[n for n,v in full.items() if None not in v and min(v)<1<max(v)]))
    dispersion={}
    for mode in MODES:
        spreads=[]
        for k in records[0]['cells']:
            if k[0]!=mode:
                continue
            vals=[r['cells'][k] for r in records]
            if all(v['eligible']=='True' for v in vals):
                ms=[float(v['total_ms']) for v in vals]
                spreads.append(max(ms)/min(ms))
        require(len(spreads)>0,'no repeated complete cells')
        dispersion[mode]=dict(cells=len(spreads),median_max_over_min=st.median(spreads),
                              max_over_min=max(spreads))
    binary,cpu,governor=records[0]['identity'][:3]
    return dict(binary=binary,cpu=cpu,governor=governor,
                source=[r['source'] for r in records],counts=[r['counts'] for r in records],
                comparisons=results,across_order_spread=dispersion)

if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('roots',type=Path,nargs=3)
    p.add_argument('--out',type=Path,required=True)
    a=p.parse_args()
    d=compare(a.roots)
    with a.out.open('x') as f:
        json.dump(d,f,indent=2,allow_nan=False)
        f.write('\n')
    for row in d['comparisons']:
        if row['pool']=='after' and row['screen']=='primary':
            print(row['mode'],[x['crossings'] for x in row['orders']],
                [x['ratios'][20] for x in row['orders']],row['reversals'])
