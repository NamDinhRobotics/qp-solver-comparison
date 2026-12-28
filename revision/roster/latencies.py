"""Export cold call latencies from a completed, checksummed roster audit."""
import argparse
from collections import Counter, defaultdict
import csv
import gzip
from io import StringIO
import json
from pathlib import Path
from statistics import median

from revision.provenance import read
from revision.replay import check_folder
from . import audit
from .design import HORIZONS, PATHS, REPEATS, WARMUP, need, schedule
from .tables import DISPLAY, LABELS

SEEDS = (0, 1, 2)
CODES = {'unsupported': 'U', 'failed': 'F', 'unscored': 'V', 'screen_failed': 'Q'}
ORDER = tuple((f,s) for f in ('sparse','condensed') for form,s in PATHS if form==f)


def outcome(row):
    """Assign exactly one category per call, including unsuccessful returns with a vector."""
    if row['unsupported']:
        return 'unsupported'
    if row['error'] or not row['found']:
        return 'failed'
    if not row['finite']:
        return 'unscored'
    return 'qualified' if row['quality'] else 'screen_failed'


def load(folder):
    check_folder(folder)
    doc = read(folder/'summary.json')
    need(doc['schema']==1 and doc['complete'] and doc['timed'] and
         set(doc['inputs'])=={'0','1','2'}, 'full timed roster audit required')
    with gzip.open(folder/'attempts.json.gz','rt') as stream:
        attempts = json.load(stream)
    # Verify every scheduled index and each denominator independently of the table.
    plans = {seed:schedule(seed) for seed in SEEDS}
    expected = {(s,i) for s,plan in plans.items() for i in range(len(plan))}
    groups = defaultdict(list)
    for row in attempts:
        seed,i = row['seed'],row['id']
        need((seed,i) in expected, 'duplicate or unexpected roster attempt')
        expected.remove((seed,i))
        n,rep,form,name = plans[seed][i]
        need((row['N'],row['repeat'],row['form'],row['solver'])==(n,rep,form,name),
             'attempt disagrees with schedule')
        need(type(row['ns']) is int and row['ns']>0 and row['end_ns']-row['start_ns']==row['ns'],
             'invalid duration')
        audit.check_result(row)
        valid = row['found'] and row['finite'] and not row['error']
        need(row['valid']==valid and row['quality']==(valid and row['V']<=1e-7 and row['D']<=1e-6),
             'inconsistent eligibility')
        groups[n,form,name].append(row)
    need(not expected and len(groups)==513 and len(attempts)==10773, 'incomplete roster schedule')
    records = audit.cells(attempts,False)
    need(len(records)==1539 and list(records.values())==read(folder/'cells.json'),
         'attempts disagree with audited cell medians or passes')
    totals = audit.summary(attempts,records,False)
    for key in ('paths','warmup','measured','errors'):
        need(totals[key]==doc[key], 'inconsistent audited '+key)
    need(doc['measured']['attempts']==7695 and doc['warmup']['attempts']==3078, 'bad denominators')
    return records, groups


def point(n,form,name,records,rows):
    target = dict(horizon=n, form=form, solver=name)
    flags = Counter()
    for phase, warm, count in [('measured',False,REPEATS),('warmup',True,WARMUP)]:
        counts = Counter(outcome(r) for r in rows if (r['repeat']<0)==warm)
        need(sum(counts.values())==len(SEEDS)*count,'incorrect '+phase+' count')
        flags.update(counts)
        target[phase+'_attempts'] = sum(counts.values())
        for key in ('qualified',*CODES):
            target[phase+'_'+key] = counts[key]
    qualified = []
    for seed in SEEDS:
        r = records[n,seed,form,name]
        value = r['median_ms'] if r['passes']['quality'] else None
        target[f'seed{seed}_ms'] = value
        if value is not None:
            qualified.append(value)
    full = len(qualified)==len(SEEDS)
    reasons = '+'.join(code for key,code in CODES.items() if flags[key])
    need(full==(not reasons), 'eligibility and rejection counts disagree')
    target.update(eligible_seeds=len(qualified),status=reasons or 'OK',
                  median_ms=median(qualified) if full else None,
                  min_seed_ms=min(qualified) if full else None,
                  max_seed_ms=max(qualified) if full else None)
    return target


def table(points):
    lookup = {(r['form'],r['solver'],r['horizon']):r for r in points}
    need(len(points)==len(lookup)==len(PATHS)*len(HORIZONS), 'table coverage')
    def display(r):
        if r['status']!='OK':
            return r['status']
        return f"{r['median_ms']:.3f}" if r['median_ms']>=.0005 else r'$<0.001$'
    lines = [r"""\begin{table}[tbp]
\centering\footnotesize
\caption{Fresh calls through the common Python interface, in milliseconds.
The Cells column counts eligible horizon--seed pairs out of 57 per path. Each time
is the median of three seed medians, each based on five measured calls.
All seven calls per seed, including two warm-ups, must pass. Letters
replace the time when any seed is ineligible. U denotes unsupported
input, F an exception or unsuccessful return, V reported success without
a finite vector of the expected shape, and Q a failed numerical screen.
Multiple letters indicate different causes across calls.}
\label{tab:roster-latencies}
\setlength{\tabcolsep}{4pt}
\begin{tabular*}{\linewidth}{@{\extracolsep{\fill}}lrrrrr@{}}
\toprule
Solver & Cells & $N=10$ & 14 & 20 & 40\\
\midrule"""]
    for form in ('sparse','condensed'):
        if form=='condensed':
            lines.append(r'\midrule')
        lines.append(r'\multicolumn{6}{@{}l}{\emph{'+form.capitalize()+r' input}}\\')
        for f,name in ORDER:
            if f!=form:
                continue
            label = 'HPIPM balance' if name=='hpipm_balance' else LABELS[name]
            count = sum(lookup[f,name,n]['eligible_seeds'] for n in HORIZONS)
            values = [display(lookup[f,name,n]) for n in DISPLAY]
            lines.append(' & '.join([label,str(count),*values])+r'\\')
    lines.extend([r'\bottomrule',r'\end{tabular*}',r'\end{table}'])
    return '\n'.join(lines)+'\n'


def export(folder,out):
    need(not out.resolve().is_relative_to(folder.resolve()), 'write outside the audit directory')
    need(not out.exists(), 'a fresh output directory is required')
    records,groups = load(folder)
    points = [point(n,f,s,records,groups[n,f,s]) for f,s in ORDER for n in HORIZONS]
    tex = table(points)
    stream = StringIO()
    writer = csv.DictWriter(stream,fieldnames=list(points[0]),lineterminator='\n')
    writer.writeheader()
    writer.writerows(points)
    out.mkdir()
    for ext,text in [('csv',stream.getvalue()),('tex',tex)]:
        with (out/('roster-latencies.'+ext)).open('x',encoding='utf-8') as file:
            file.write(text)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('folder',type=Path)
    p.add_argument('--out',type=Path,required=True)
    args = p.parse_args()
    export(args.folder,args.out)


if __name__=='__main__':
    main()
