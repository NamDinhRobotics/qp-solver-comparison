"""Regenerate the article tables from the separate archive, validation and revision data."""
import argparse
import collections
import csv
import json
from pathlib import Path
import math
import statistics as st

REPO=Path(__file__).resolve().parents[1]
VAL=REPO/'supplementary/results'
HERE=REPO/'revision/results'
SOLVER={'clarabel':'Clarabel','cvxopt':'CVXOPT','daqp':'DAQP','ecos':'ECOS',
        'highs':'HiGHS','osqp':'OSQP','piqp':'PIQP','proxqp':'ProxQP',
        'qpalm':'QPALM','quadprog':'quadprog','scs':'SCS'}

def read(path):
    return json.loads(path.read_text())

def out(dest,name,body):
    with (dest/name).open('x') as f:
        f.write(body.rstrip()+'\n')

def row(*fields):
    return ' & '.join(map(str,fields))+r' \\'

def short(x,n=3):
    if x is None:
        return r'\nd'
    return f'{x:.{n}f}'

def sci(x):
    if x is None:
        return r'\nd'
    if x==0.:
        return '0'
    a,b=f'{x:.1e}'.split('e')
    return '$'+a+r'\cdot10^{'+str(int(b))+'}$'

def base(dest):
    old=read(REPO/'results.json')['instances']
    summary=read(VAL/'crossover.json')
    checks=read(HERE/'public_inputs.json')
    assert checks['cells']==255 and checks['reference_kkt_max']<=1e-9
    body=[]
    for key,label in SOLVER.items():
        pairs=[]
        for N in (10,20,30,40):
            a,b=[old[f'srbd_mpc_{s}_N{N}']['rows'][key] for s in ('sparse','condensed')]
            if a.get('found') and b.get('found'):
                pairs.append(short(a['median_ms']/b['median_ms']))
            else:
                pairs.append(r'\nd')
        within=summary['rosters']['complete_within_'+key]
        c=[(int(n),e['median']) for n,e in within['curve'].items() if e and e.get('median') is not None]
        if not c:
            result=r'\nd'
        elif not within['brackets']:
            result='S' if all(v>1 for n,v in c) else 'C'
            assert (result=='S') or all(v<1 for n,v in c)
            if len(c)!=17:
                result+=r'$^*$'
        else:
            result=', '.join(f'{x}--{y}' for x,y in within['brackets'])
        r=checks['rows'].get(key)
        body.append(row(label,*pairs,result,r['cells'] if r else 0,short(r['largest'],4)
                        if r and r['largest']>.0001 else (sci(r['largest']) if r else r'\nd')))
    out(dest,'historical.tex',r"""\begin{table}[tbp]
\centering\small
\caption{Sparse time divided by condensed time. The first four columns
use the unrounded archived cold Python medians. A value below one favors
the sparse form. In the validation sweep, S or C denotes the faster
form at every integer $N=8$--24 and a bracket shows where that choice
changed, before screening. The asterisk omits the incomplete $N=9$ cell. The last columns give the number of paired
validation cells passing both screens in both forms and the largest
component difference over the full force sequence, in newtons.
Missing pairs have no ratio or error estimate.}
\label{tab:archive}
\setlength{\tabcolsep}{4pt}
\begin{tabular}{@{}lrrrrcrr@{}}
\toprule
 & \multicolumn{4}{c}{Archive $N$} & \multicolumn{3}{c}{Validation}\\
\cmidrule(lr){2-5}\cmidrule(l){6-8}
Solver & 10 & 20 & 30 & 40 & Choice & Cells & $\norm{\Delta U}$\\
\midrule
""" + '\n'.join(body)+r"""
\bottomrule
\end{tabular}
\end{table}""")
    body=[]
    h=read(VAL/'structured.json')['tables']
    for method,code in [('qpSWIFT','qpswift'),('PIQP','piqp'),('HPIPM balance','hpipm_balance'),
                        ('HPIPM speed-abs','hpipm_speed_abs'),('HPIPM cap 100','hpipm_speed_abs_iter100')]:
        fields=[]
        for n in ('N10','N20','N30','N40','WBC'):
            r=h[n][code]
            assert r['n_attempted']==225
            fields.append(short(r['cold_ms']['median_block_median']) if r['n_eligible']==225
                          else f"({r['n_eligible']})")
        body.append(row(method,*fields))
    out(dest,'structured.tex',r"""\begin{table}[tbp]
\centering\small
\caption{Structured and sparse baselines in the validation data.
Cold times in milliseconds start at prepared solver formats. Each cell
has 225 attempts. A time requires 15 complete run--seed blocks.
Parentheses give eligible counts in any incomplete cell. The cap-100
row changes only the iteration cap of the speed-abs setting.}
\label{tab:structured}
\begin{tabular}{@{}lrrrrr@{}}
\toprule
Solver & $N=10$ & 20 & 30 & 40 & WBC\\
\midrule
""" + '\n'.join(body)+r"""
\bottomrule
\end{tabular}
\end{table}""")


def accuracy(dest,folder):
    d=read(folder/'accuracy.json')
    rows={(r['case'],r['solver'],r['mode']):r for r in d['rows']}
    assert d['attempts']==4400 and len(rows)==44
    body=[]
    for case,label in [('sparse40','Sparse MPC, $N=40$'),('synthetic','Synthetic WBC')]:
        body.append(r'\multicolumn{8}{@{}l}{\emph{'+label+r'}}\\')
        for s,name in SOLVER.items():
            a,b=(rows[case,s,k] for k in ['default','tight'])
            assert a['n']==b['n']==100
            if not a['found'] and not b['found']:
                assert s=='quadprog' and case=='sparse40'
                body.append(row(name,r'\multicolumn{7}{l}{Sparse input unsupported in both arms}'))
                continue
            assert a['found']==b['found']==100
            def t(x):
                v=x['time_ms']['median']
                return f'{v:.3g}'
            body.append(row(name,t(a),t(b),f"{a['quality']}/{b['quality']}",b['primal_pass'],
                            b['kkt_pass'] if b['complete_duals']==100 else r'\nd',
                            sci(b.get('dx_max')),sci(b.get('action_max'))))
        if case=='sparse40':
            body.append(r'\midrule')
    out(dest,'accuracy.tex',r"""\begin{table}[tbp]
\centering\footnotesize
\caption{Revision tolerance experiment. Each setting has 100 measured
cold calls. D and T denote default and tighter requests. Times are
medians in milliseconds. Q gives the number passing
Eq.~\eqref{eq:screen} at D/T. The remaining columns use T only.
V counts calls with $\V\le10^{-9}$. K counts calls whose largest
residual in Eq.~\eqref{eq:kkt} is at most $10^{-6}$. The last two
columns give maximum component errors in the full decision and in the
first force command, respectively. For WBC the latter comprises all 12
force components.}
\label{tab:newaccuracy}
\setlength{\tabcolsep}{3.2pt}
\begin{tabular}{@{}lrrrrrrr@{}}
\toprule
Solver & D & T & Q (D/T) & V & K & $\norm{\Delta x}$ & $\norm{\Delta u_0}$ (N)\\
\midrule
"""+'\n'.join(body)+r"""
\bottomrule
\end{tabular}
\end{table}""")

def stress(dest,folder):
    d=read(folder/'stress.json')
    assert d['attempts']==12100
    body=[]
    for s,name in SOLVER.items():
        rows=[r for r in d['rows'] if r['solver']==s]
        assert len(rows)==11
        def count(task,field):
            return sum(r[field] for r in rows if r['case'].endswith(task))
        fault=next(r for r in rows if r['case']=='impossible_request')
        push=next(r for r in rows if r['case']=='nominal_0123_push')
        assert count('_push','found')==count('_push','complete_duals')==400
        force_max=max(r['force_max'] for r in rows if r['case'].endswith('_push'))
        body.append(row(name,count('_rest','quality'),count('_push','quality'),count('_push','kkt_pass'),
                        sci(force_max) if force_max<.001 else short(force_max),
                        count('_push','on_time_quality'),short(push['time_ms']['median']),
                        short(fault['with_backup_ms']['median']),fault['backup_on_time']))
    out(dest,'stress.tex',r"""\begin{table}[tbp]
\centering\small
\caption{Go2 snapshots at default settings. Rest and push each have
400 calls per solver. Q counts passes of Eq.~\eqref{eq:screen} and
D counts passes within 1\,ms. All push calls returned success.
K counts passes of the separate $10^{-6}$ KKT test. $E$ gives the
largest force component error across pushes in newtons.
The push median in ms refers to nominal four-foot support.
Recovery includes rejection of the infeasible request and the DAQP
solve of the relaxed task. Its last column counts screen passes within
1\,ms out of 100 requests.}
\label{tab:stress}
\setlength{\tabcolsep}{3.3pt}
\begin{tabular}{@{}lrrrrrrrr@{}}
\toprule
& Rest & \multicolumn{5}{c}{Push} & \multicolumn{2}{c}{Recovery}\\
\cmidrule(lr){3-7}\cmidrule(l){8-9}
Solver & Q & Q & K & $E$ & D & ms & ms & D\\
\midrule
"""+'\n'.join(body)+r"""
\bottomrule
\end{tabular}
\end{table}""")


def mixed(dest,folder):
    d=read(folder/'mixed.json')
    assert d['measured']==40000 and d['warmup']==400
    fields=[]
    for k in ['daqp','quadprog','piqp','osqp']:
        a=d['rows'][k]['all']
        assert a['n']==10000
        fields.append(row(SOLVER[k],*(short(a[v]/1000) for v in ['median_us','p99_us','max_us']),
                          a['backup'],a['late'],a['delivered'],a['delivered_in_budget']))
    out(dest,'mixed.tex',r"""\begin{table}[tbp]
\centering\small
\caption{Mixed Go2 stream with 10,000 spaced requests per primary path.
Times in ms include the online checks and any backup solve. Late calls
exceed 1\,ms. Q counts acceptable results for the delivered task,
which permits a relaxed acceleration request on recovery. D counts
those acceptable results within 1\,ms.}
\label{tab:mixed}
\setlength{\tabcolsep}{3.9pt}
\begin{tabular}{@{}lrrrrrrr@{}}
\toprule
Primary & Median & p99 & Max & Backups & Late & Q & D\\
\midrule
"""+'\n'.join(fields)+r"""
\bottomrule
\end{tabular}
\end{table}""")
def gpu(dest,folder):
    tables=[]
    for stem,kernel in [('cuda','Block'),('warp','Warp')]:
        d=read(folder/(stem+'.json'))
        assert d['count']==10000 and d['warm']==50
        body=[]
        for key,case in [('synthetic','Synthetic'),('nominal_0123_rest','Go2 rest'),
                         ('nominal_0123_push','Go2 loaded')]:
            obj=d['rows'][key]
            s=obj['single']
            for mode in ('host','resident','reload'):
                m=s[mode]
                assert m['n']==m['good']==10000 and m['code_errors']==0 and m['warm_good']==50
                assert max(m['abs_kkt_max'])<=1e-6
            body.append(row(kernel,case,*(short(s[mode][field+'_us'],2)
                             for mode,field in [('host','median'),('resident','median'),
                                               ('resident','p99'),('resident','max'),('reload','median')])))
        tables.extend(body)
    opts=r'\setlength{\tabcolsep}{4.4pt}'
    header=r"""\begin{table}[tbp]
\centering\footnotesize
\caption{Native single-command times in microseconds. Each entry uses
10,000 measured requests. The CPU runs the host control for the
corresponding build. The GPU retains the reduced matrices except in
the reload column.}
\label{tab:gpu}
"""+opts+r"""
\begin{tabular}{@{}llrrrrr@{}}
\toprule
 & & CPU & \multicolumn{3}{c}{GPU resident} & Reload\\
\cmidrule(lr){4-6}
Kernel & Input & Median & Median & p99 & Max & Median\\
\midrule
"""
    out(dest,'gpu.tex',header+'\n'.join(tables[:3])+r"""
\midrule
"""+'\n'.join(tables[3:])+r"""
\bottomrule
\end{tabular}
\end{table}""")
    body=[]
    for stem,kernel in [('cuda','Block'),('warp','Warp')]:
        d=read(folder/(stem+'.json'))
        for key,case in [('synthetic','Synthetic'),('nominal_0123_rest','Go2 rest'),
                         ('nominal_0123_push','Go2 loaded')]:
            b=d['rows'][key]['batches']
            for k,v in b.items():
                for mode in ('host','resident'):
                    x=v[mode]
                    assert x['n']==100 and x['good']==int(k)*100 and x['warm_good']==int(k)*5
                    assert max(x['abs_kkt_max'])<=1e-6
            body.append(row(kernel,case,*(short(b[str(k)]['host']['median_us']/
                                                b[str(k)]['resident']['median_us'],2)
                                          for k in (1,8,64,512))))
    out(dest,'batches.tex',r"""\begin{table}[tbp]
\centering\small
\caption{Ratio of median serial CPU time to median resident GPU time
per batch. Values above one favor the GPU. At each size $B$, 100 paired
batches use the same vectors on both paths. The separate single-command
test in Table~\ref{tab:gpu} interleaves six modes. Even $B=1$ here
has a different call sequence.}
\label{tab:batches}
\begin{tabular}{@{}llrrrr@{}}
\toprule
Kernel & Input & $B=1$ & 8 & 64 & 512\\
\midrule
"""+'\n'.join(body[:3])+r"""
\midrule
"""+'\n'.join(body[3:])+r"""
\bottomrule
\end{tabular}
\end{table}""")
def polygon(dest,folder):
    d=read(folder/'polygon.json')
    assert d['sides']==16 and d['attempts']==8800 and d['warmups']==264
    assert d['cone_tolerance_N']==1e-6
    a=read(folder/'contact.json')
    assert set(a['cases'])==set(d['by_case']['outer'])==set(d['by_case']['inner'])
    for v in a['cases'].values():
        s=v['variants']
        assert s['inner_16']['min_cone_margin_N']>=-1.e-8
        assert all(abs(x['witness']['gap'])<1.e-7 for x in s.values())
    fields=[]
    for mode in ['outer','inner']:
        sub=d['by_solver'][mode]
        assert set(sub)==set(SOLVER)
        for label in ('n','success','quality','quality_and_cone','all_in_time','late'):
            assert sum(v[label] for v in sub.values())==d['by_mode'][mode][label]
    for solver,label in SOLVER.items():
        boxes=[]
        for mode in ['outer','inner']:
            v=d['by_solver'][mode][solver]
            assert v['n']==400
            assert 0<=v['all_in_time']<=v['quality_and_cone']<=v['quality']<=v['success']<=400
            boxes += [short(v['median_us']/1000),v['quality'],v['quality_and_cone'],v['all_in_time']]
        fields.append(row(label,*boxes))
    out(dest,'polygon.tex',r"""\begin{table}[tbp]
\centering\footnotesize
\caption{Paired friction study with 100 fresh calls per loaded task,
400 per solver and model. Times are pooled medians in ms. Q counts
calls passing Eq.~\eqref{eq:screen} for the specified model. C also
requires the circular cone to within $10^{-6}$\,N at every contact.
D adds the 1\,ms service limit. This is a separate recording from
Table~\ref{tab:stress}.}
\label{tab:polygon}
\setlength{\tabcolsep}{4.3pt}
\begin{tabular}{@{}lrrrrrrrr@{}}
\toprule
& \multicolumn{4}{c}{Outer square} & \multicolumn{4}{c}{Inscribed 16-gon}\\
\cmidrule(lr){2-5}\cmidrule(l){6-9}
Solver & Time & Q & C & D & Time & Q & C & D\\
\midrule
"""+'\n'.join(fields)+r"""
\bottomrule
\end{tabular}
\end{table}""")

def event_counts(dest,folder):
    """Keep failures and overruns on the same indices as the reset/warm contrasts."""
    summary=read(folder/'dynamic/summary.json')
    assert summary['complete'] and summary['all_guards_verified']
    data={}
    for v in summary['ratios']:
        if (v['numerator'],v['denominator'])!=('reset','warm'):
            continue
        k=tuple(v[name] for name in ('scenario','window','N','form','api'))
        assert k not in data
        data[k]=v
    lines=[]
    for scenario,window,label,n in [
            ('baseline','updates','Baseline',177),('stress','updates','Force limits',177),
            ('stress','jump','Target change',27),('stress','between','Between',150),
            ('trot','updates','Trot',177),('trot','at','Switch',27)]:
        if lines:
            lines.append(r'\midrule')
        for horizon in (10,20,30,40):
            for form in ('condensed','sparse'):
                fields=[label if horizon==10 and form=='condensed' else '',
                        form[0].upper()+str(horizon)]
                for api in ('daqp','proxqp','osqp'):
                    v=data[scenario,window,horizon,form,api]
                    assert v['steps']==n and v['n_seeds']==3
                    for field in ('pass','above30_ms'):
                        a,b=(v[p+'_'+field] for p in ('num','den'))
                        assert 0<=a<=n and 0<=b<=n
                        if field=='pass':
                            a,b=n-a,n-b
                        fields.append(str(a)+'/'+str(b))
                lines.append(row(*fields))
    out(dest,'dynamic-events.tex',r"""\begin{table}[p]
\centering\scriptsize
\caption{Unsuccessful or inaccurate updates and deadline overruns
for the matched windows of Table~\ref{tab:dynamic-replay}.}
\label{tab:dynamic-events}
\setlength{\tabcolsep}{3pt}
\begin{tabular*}{\linewidth}{@{\extracolsep{\fill}}llrrrrrr@{}}
\toprule
& & \multicolumn{2}{c}{DAQP} & \multicolumn{2}{c}{ProxQP} & \multicolumn{2}{c}{OSQP}\\
Window & Form, $N$ & Reject & Late & Reject & Late & Reject & Late\\
\midrule
"""+'\n'.join(lines)+r"""
\bottomrule
\end{tabular*}\par\smallskip
\begin{minipage}{.99\linewidth}\footnotesize
Each entry gives reset/warm counts in that order. C denotes condensed
and S explicit states. Each path has 177 updates across three seeds,
excluding initialization. Force limits split into 27 target changes
and 150 intervening steps. The 27 support switches are a subset of
trot updates. Reject counts a failed status, invalid vector or failed
numerical check. Subtract it from the window size for the accepted
count. Late counts times above 30\,ms, irrespective of quality.
The two counts can overlap. Ratio eligibility also requires successful
priming and acceptable results on the full measured sequence.
\end{minipage}
\end{table}""")

def build(dest,folder):
    if not __debug__:
        raise RuntimeError('assertions required')
    dest.mkdir(exist_ok=False)
    base(dest)
    accuracy(dest,folder)
    stress(dest,folder)
    mixed(dest,folder)
    gpu(dest,folder)
    polygon(dest,folder)
    event_counts(dest,folder)

if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--summary',type=Path,required=True)
    p.add_argument('--out',type=Path,required=True)
    a=p.parse_args()
    build(a.out,a.summary)
