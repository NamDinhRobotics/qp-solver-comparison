"""Typeset overall and event results of a complete ProxQP recovery audit."""
import argparse
from hashlib import sha256
import json
import math
from pathlib import Path
from statistics import median

TASKS = (('stress', 'Force limits', 'jump'), ('trot', 'Trot', 'at'))
FORMS = ('condensed', 'sparse')
LEGS = ('reset', 'warm')
DASH = r'\textemdash'


def require(ok, reason):
    if not ok:
        raise ValueError(reason)


def number(x):
    if x < .005:
        return r'$<0.01$'
    if x >= 1000:
        return r'$\geq1000$'
    return f'{x:.2f}' if x < 100 else f'{x:.0f}'


def checked_ratio(row, steps, show_range=False):
    """Recheck denominators and qualification before displaying a recorded ratio."""
    seeds = row['seeds']
    require([s['seed'] for s in seeds] == [0, 1, 2] and row['updates_per_arm'] == 3*steps,
            'missing paired seed or update')
    for leg in LEGS:
        pooled = row[leg]
        parts = [s[leg] for s in seeds]
        require(pooled['groups'] == 3*steps and all(p['groups'] == steps for p in parts),
                'wrong group denominator')
        for k in ('quality', 'retries', 'late'):
            require(all(type(p[k]) is int and 0 <= p[k] <= steps for p in parts) and
                    pooled[k] == sum(p[k] for p in parts), 'invalid count ' + k)
        require(all(not s['complete_path'] or s[leg]['quality'] == steps for s in seeds),
                'quality failure in a qualified path')
    eligible = all(s['complete_path'] for s in seeds)
    require(row['eligible'] is eligible, 'contradictory path qualification')
    value, bounds = row['qualified_ratio'], row['qualified_range']
    if not eligible:
        require(value is None and bounds is None, 'unqualified value present')
        return DASH
    ratios = []
    for seed in seeds:
        a, b = (seed[leg]['median_ms'] for leg in LEGS)
        require(all(math.isfinite(t) and t > 0 for t in (a, b)), 'invalid measured median')
        ratios.append(a/b)
    require(value == median(ratios) and bounds == [min(ratios), max(ratios)],
            'qualified ratio or range disagrees with seed medians')
    interval = f' [{number(bounds[0])}--{number(bounds[1])}]' if show_range else ''
    return number(value) + interval


def counts(row, field):
    return '/'.join(str(row[leg]['groups'] - row[leg]['quality'] if field == 'failed'
                        else row[leg][field]) for leg in LEGS)


def body(summary):
    require(summary['schema'] == 1 and summary['complete'] and summary['combined_timing'] and
            summary['profile']['timed'] and not summary['profile']['smoke'] and
            summary['profile']['configuration']['deadline_ns'] == 30_000_000 and
            summary['totals']['updates']['groups'] == 5664, 'complete timed audit required')
    rows = {(r['scenario'], r['form'], r['N'], r['window']): r for r in summary['ratios']}
    require(len(rows) == len(summary['ratios']), 'duplicate contrast')
    lines = []
    for task, label, event in TASKS:
        if lines:
            lines.append(r'\midrule')
        for form in FORMS:
            if form == 'sparse':
                lines.append(r'\addlinespace[2pt]')
            for n in (10, 20, 30, 40):
                key = (task, form, n)
                require(all((*key, w) in rows for w in ('updates', event)), 'missing contrast')
                full, at = rows[key + ('updates',)], rows[key + (event,)]
                ratio = checked_ratio(full, 59, show_range=True)
                special = checked_ratio(at, 9)
                require(full['eligible'] == at['eligible'], 'window qualification differs')
                fields = [label if n == 10 and form == 'condensed' else '',
                          form.capitalize() if n == 10 else '', str(n), ratio, special,
                          *(counts(full, k) for k in ('retries', 'failed', 'late'))]
                lines.append(' & '.join(fields) + r' \\')
    return '\n'.join(lines)


def render(summary, digest):
    return ('% Recovery audit SHA-256 ' + digest + '\n' + r"""\begin{table}[tbp]
\centering
\begin{minipage}{\ifdim\linewidth>120mm 120mm\else\linewidth\fi}
\centering\footnotesize
\caption{ProxQP with at most one fresh retry per update. Ratios above one favor retaining the previous iterate.}
\label{tab:recovery}
\setlength{\tabcolsep}{1.5pt}
\begin{tabular*}{\linewidth}{@{\extracolsep{\fill}}llrrrrrr@{}}
\toprule
Task & Form & $N$ & Ratio [range] & Event & Retries & Failed & Late \\
\midrule
""" + body(summary) + r"""
\bottomrule
\end{tabular*}\par\smallskip
\raggedright
For each seed we divide the median reset time by the median warm time
over 59 updates. Ratio gives the median [range] across three seeds.
Event uses only the nine command jumps or support switches per seed.
A dash marks a failed quality check anywhere on either path.
Counts give reset/warm totals over 177 updates each. Failed includes
unsolved and rejected final results. Late counts updates exceeding
30\,ms including any retry. Failures and delays can overlap.
\end{minipage}
\end{table}
""")


def export(source, out):
    raw = source.read_bytes()
    tex = render(json.loads(raw), sha256(raw).hexdigest())
    out.mkdir(parents=True, exist_ok=False)
    with (out/'recovery.tex').open('x', encoding='utf-8') as f:
        f.write(tex)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('summary', type=Path)
    parser.add_argument('--out', required=True, type=Path)
    args = parser.parse_args()
    export(args.summary, args.out)


if __name__ == '__main__':
    main()
