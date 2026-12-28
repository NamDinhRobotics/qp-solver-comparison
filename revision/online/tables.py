"""Typeset only audited, guarded online feedback summaries."""
import argparse
import hashlib
import json
import math
from pathlib import Path

LABELS = {'piqp': 'PIQP', 'osqp': 'OSQP', 'osqp_tight': r'OSQP $10^{-9}$'}
RULES = {'deadline': r'30\,ms', 'no_deadline': 'No limit'}


def require(cond, reason):
    if not cond:
        raise ValueError(reason)


def events(items, offset=0):
    return '/'.join('--' if x is None else str(x+offset) for x in items)


def rms(v, digits):
    a, b, c = (v[k] for k in ('minimum', 'median', 'maximum'))
    require(0 <= a <= b <= c and math.isfinite(c), 'invalid RMS range')
    lo, mid, hi = (f'{x:.{digits}f}' for x in (a,b,c))
    return mid if lo == hi else mid + r'\,[' + lo + '--' + hi + ']'


def row(*values):
    return ' & '.join(map(str, values)) + r' \\'


def body(top, bottom, window, runs, preview=False):
    title = r'\textbf{Partial preview.} ' if preview else ''
    count = 'one run' if runs==1 else f'{runs} runs'
    label = 'online-preview' if preview else 'online'
    return r"""\begin{table}[tbp]
\centering
\begin{minipage}{\ifdim\linewidth>147mm 147mm\else\linewidth\fi}
\caption{""" + title + r"""Sparse $N=40$ standing MPC, """ + count + r""".
Settings are defaults unless marked. Shared calls count once.
Both policies reject invalid calls, which may also be late ($>30$\,ms).
RMS errors over the first """ + str(window) + r""" transitions are medians across runs.
Brackets give the range when the rounded extremes differ.}
\label{tab:""" + label + r"""}
\centering\footnotesize
\setlength{\tabcolsep}{1.6pt}
\begin{tabular*}{\linewidth}{@{\extracolsep{\fill}}lrrrrrrcc@{}}
\toprule
Setting & Calls & Shared & Invalid & Late & Valid late & Median (ms) & Split & First $\Delta u$\\
\midrule
""" + '\n'.join(top) + r"""
\midrule
\end{tabular*}\par
\begin{tabular*}{\linewidth}{@{\extracolsep{\fill}}llrrccc@{}}
Setting & Budget & Held/steps & Full & Exit & Position (mm) & Attitude ($^\circ$)\\
\midrule
""" + '\n'.join(bottom) + r"""
\bottomrule
\end{tabular*}\par
\smallskip
\raggedright
Split, first $\Delta u$ and exit give the first policy decision mismatch,
force component difference above $10^{-9}$\,N and 0.10\,rad crossing.
Steps start at one and appear in run order. A dash means no event.\par
\end{minipage}
\end{table}
"""


def render(d, preview=False):
    require(d['timed'] is True and d.get('guards'), 'timed guard records required')
    runs = sorted(map(int, d['trials']))
    n = len(runs)
    require(1 <= n <= 3 and runs==sorted(set(runs)) and set(runs) <= {0,1,2}
            and d['guards']['count']==n, 'guard count')
    require((d['eligible'] and runs==[0,1,2]) if not preview else
            (not d['eligible'] and n<3), 'use --preview only for partial guarded runs')
    require((d['N'], d['steps'], d['budget_ms'], d['priming'])==(40,120,30,3*n),
            'unexpected feedback design')
    require(set(d['unique_by_arm'])==set(d['policies'])==set(LABELS)
            and len(d['paired'])==3*n, 'incomplete design')
    top, bottom = [], []
    total = common = 0
    window = d['steps']
    for arm,label in LABELS.items():
        a = d['unique_by_arm'][arm]
        pairs = sorted((p for p in d['paired'] if p['arm']==arm), key=lambda p:p['run'])
        require([p['run'] for p in pairs]==runs, 'missing run pair')
        splits, changes = [], []
        for p in pairs:
            split, change = p['first_decision_t'], p['first_input_gt_1e_minus9_N_t']
            require((split is None and p['shared']==p['joint_exposures']) or
                    (split is not None and 0 <= split < p['joint_exposures']
                     and p['shared']==split+1), 'bad shared prefix')
            require(change is None or (split is not None and split <= change < p['joint_exposures']),
                    'force difference before decision')
            splits.append(split)
            changes.append(change)
        require(sum(p['unique_calls'] for p in pairs)==a['n']==a['valid']+a['invalid']
                and sum(p['shared'] for p in pairs)==a['shared']
                and a['late']==a['valid_late']+a['invalid_late']
                and 0 < a['median_ms'] <= a['max_ms'] < math.inf, 'request accounting')
        total += a['n']
        common += a['shared']
        top.append(row(label, a['n'], a['shared'], a['invalid'], a['late'], a['valid_late'],
                       f"{a['median_ms']:.2f}", events(splits,1), events(changes,1)))
        exposures = 0
        for policy,budget in RULES.items():
            group = d['policies'][arm][policy]
            obs, exits, errors = (group[k] for k in ('observed','exits','common_rms'))
            require(group['trajectories']==len(exits)==n and group['completed']==exits.count(None)
                    and all(k is None or 1 <= k <= 120 for k in exits), 'exit count')
            require(obs['n']==sum(120 if k is None else k for k in exits)
                    and obs['held']==obs['invalid']+(obs['valid_late'] if policy=='deadline' else 0)
                    and group['common']['n']==n*d['common_steps'], 'delivery count')
            window = min(window, *(k-1 if k is not None else 120 for k in exits))
            exposures += obs['n']
            bottom.append(row(label,budget,f"{obs['held']}/{obs['n']}",f"{group['completed']}/{n}",
                              events(exits),rms(errors['position_mm'],2),rms(errors['attitude_deg'],3)))
        require(exposures==a['n']+a['shared'], 'exposure accounting')
    require(total==d['requests'] and common==d['shared_requests']
            and total+common==d['policy_exposures'] and window==d['common_steps']>0,
            'incorrect total or comparison window')
    return body(top, bottom, window, n, preview)


def export(source, out, preview=False):
    payload = source.read_bytes()
    receipt = source.parent/'receipt.json'
    if receipt.is_file():
        require(json.loads(receipt.read_text())[source.name]==hashlib.sha256(payload).hexdigest(),
                'summary checksum mismatch')
    tex = render(json.loads(payload), preview)
    out.mkdir(exist_ok=False)
    name = 'online-preview.tex' if preview else 'online.tex'
    with (out/name).open('x') as f:
        f.write(tex)
    return out/name


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('summary', type=Path)
    p.add_argument('--out', type=Path, required=True)
    p.add_argument('--preview', action='store_true', help='separate file for partial guarded data')
    args = p.parse_args()
    print(export(args.summary, args.out, args.preview))


if __name__ == '__main__':
    main()
