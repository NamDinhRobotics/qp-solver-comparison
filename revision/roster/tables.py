"""Typeset complete common-interface results. Every reported cell needs all three seeds."""
import argparse
import csv
from pathlib import Path
from revision.provenance import read, need
from revision.replay import check_folder
from revision.tables import SOLVER, out, row
from .audit import ALL, ORIGINAL, POOLS
from .design import HORIZONS

LABELS = {**SOLVER, 'eiquadprog':'eiquadprog','qpmad':'qpmad','qpoases_mpc':'qpOASES MPC',
          'hpipm_balance':'HPIPM', 'qpswift':'qpSWIFT'}
SIZES = ('wrappers','plus_pair','original14','without_pair','all16','fixed16')
NAMES = ('Original eleven','Eleven + pair','Original fourteen','Sixteen less pair',
         'All sixteen','Fixed per form')
DISPLAY = (10,14,20,40)


def value(r):
    if r['median'] is None:
        return r'\nd'
    x = r['median']
    return f'{x:.3f}' if x<.1 or abs(x-1)<.05 else f'{x:.2f}'


def series(curve):
    need(tuple(r['N'] for r in curve)==HORIZONS,'expected all horizons')
    lookup = {}
    for r in curve:
        need(r['paired']==len(r['pairs']) and (r['median'] is None)==(r['paired']<3),
             'partial comparison')
        lookup[r['N']] = r
    return [value(lookup[k]) for k in DISPLAY]


def body(d):
    need(d['complete'] and d['timed'] and d['measured']['attempts']==7695 and
         d['warmup']['attempts']==3078 and len(d['paths'])==27,'incomplete grid')
    curves = d['curves']['quality']
    answers = []
    for s in ALL:
        cells = []
        for form in ('sparse','condensed'):
            k = form+'/'+s
            if k in d['paths']:
                v = d['paths'][k]
                need(v['cells']==57 and v['attempts']==285,'wrong path count')
                cells.append(v['complete']['quality'])
            else:
                cells.append(r'\nd')
        ratios = series(curves['within_'+s]['curve']) if s in ORIGINAL else [r'\nd']*4
        answers.append(row(LABELS[s],*cells,*ratios))
    pool_rows = []
    for key,name in zip(SIZES,NAMES):
        v = curves[key]
        pool_rows.append(row(name,*(len(v['solvers'][f]) for f in ('sparse','condensed')),
                             *series(v['curve'])))
    return r"""\begin{table}[tbp]
\centering\footnotesize
\caption{Common Python interface for all sixteen solvers. In the upper
panel S and C count sparse and condensed cells passing $V$ and $D$ out
of 57 per tested path, including two warm-ups in the eligibility check.
In the lower panel S and C count candidate paths in each pool before
selection of each seed's fastest eligible path. The pair is qpmad and eiquadprog. Fixed per form
requires eligibility at all 57 inputs of that form. Columns headed by
$N$ give the median of the three paired sparse/condensed ratios.
A dash denotes an untested form or insufficient paired coverage.
A zero denotes a tested path with no eligible cells.}
\label{tab:roster-full}
\setlength{\tabcolsep}{4.2pt}
\begin{tabular}{@{}lrrrrrr@{}}
\toprule
Solver & S & C & $N=10$ & 14 & 20 & 40\\
\midrule
""" + '\n'.join(answers[:11]) + r"""
\midrule
""" + '\n'.join(answers[11:]) + r"""
\midrule
Pool & S & C & $N=10$ & 14 & 20 & 40\\
\midrule
""" + '\n'.join(pool_rows) + r"""
\bottomrule
\end{tabular}
\end{table}"""


def write_csv(d,path):
    with path.open('x',newline='') as stream:
        w = csv.writer(stream)
        w.writerow(['screen','pool','horizon','paired_seeds','median','min','max',
                    'ratio_seed0','ratio_seed1','ratio_seed2'])
        for screen,choices in sorted(d['curves'].items()):
            for key,v in sorted(choices.items()):
                for point in v['curve']:
                    lookup = {e['seed']:e['ratio'] for e in point['pairs']}
                    w.writerow([screen,key,point['N'],point['paired'],point['median'],
                                *(point['span'] or [None,None]),*(lookup.get(j) for j in range(3))])


if __name__=='__main__':
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('summary',type=Path)
    p.add_argument('--out',type=Path,required=True)
    a = p.parse_args()
    check_folder(a.summary.parent)
    doc = read(a.summary)
    table = body(doc)
    a.out.mkdir()
    out(a.out,'roster.tex',table)
    write_csv(doc,a.out/'ratios.csv')
