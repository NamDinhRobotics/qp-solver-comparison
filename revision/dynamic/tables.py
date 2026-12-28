"""Optional LaTeX tables from a complete, audited dynamic campaign."""
import argparse
import hashlib
import json
from pathlib import Path


SCENARIOS = {'baseline': 'Baseline', 'stress': 'Force limits', 'trot': 'Trot'}
FORMS = ('condensed', 'sparse')
NAMES = {'daqp': 'DAQP', 'proxqp': 'ProxQP', 'osqp': 'OSQP'}
HORIZONS = (10, 20, 30, 40)
NL = r' \\'


def load(source):
    checks = (source.parent/'SHA256SUMS').read_text().splitlines()
    fingerprint = hashlib.sha256(source.read_bytes()).hexdigest()
    if not any(line.split() == [fingerprint, source.name] for line in checks):
        raise ValueError('summary hash does not match the analysis')
    s = json.loads(source.read_text())
    if not s['complete'] or not s['timed'] or s['smoke'] or not s['all_guards_verified']:
        raise ValueError('tables require the complete measured campaign')
    ratios = {(r['scenario'], r['N'], r['form'], r['api'], r['window'],
               r['numerator'], r['denominator']): r for r in s['ratios']}
    paths = {(p['scenario'], p['N'], p['form'], p['api'], p['leg']): p
             for p in s['paths']}
    return ratios, paths, fingerprint


def ratio_cell(k, ratios, paths):
    r = ratios[k]
    if r['qualified_ratio'] is not None:
        return f"{r['qualified_ratio']:.2f}"
    pair = [paths[k[:4] + (leg,)] for leg in k[-2:]]
    if any(p['success'] < p['n'] or p['priming_failed'] for p in pair):
        return r'\textsf{F}'
    return r'\textsf{Q}'


def save(out, name, cap, header, lines, foot, source_digest):
    with (out/(name+'.tex')).open('x') as f:
        f.write('% Dynamic replay summary SHA-256 '+source_digest+'\n')
        f.write(r'\begin{table}[tbp]'+'\n'+r'\centering\small'+'\n')
        f.write(r'\caption{'+cap+'}\n'+r'\label{tab:'+name+'}\n')
        f.write(r'\setlength{\tabcolsep}{4pt}'+'\n')
        f.write(r'\begin{tabular}{@{}llrrrrrr@{}}'+'\n'+r'\toprule'+'\n')
        for row in header:
            f.write(' & '.join(row)+NL+'\n')
        f.write(r'\midrule'+'\n')
        for row in lines:
            f.write((r'\midrule' if row is None else ' & '.join(row)+NL)+'\n')
        f.write(r'\bottomrule'+'\n'+r'\end{tabular}\par\smallskip'+'\n')
        f.write(r'\begin{minipage}{.96\linewidth}\footnotesize '+foot+
                r'\end{minipage}'+'\n'+r'\end{table}'+'\n')


def export(source, out):
    ratios, paths, fingerprint = load(source)
    out.mkdir(parents=True, exist_ok=False)
    note = (r'C and S denote condensed and sparse formulations. DAQP uses dense '
            r'storage for both. For each seed we divide the median times over the '
            r'same update indices, then take the median of the three ratios. '
            r'\textsf{F} marks a solver or initialization failure in either path. '
            r'\textsf{Q} marks a numerical screen failure without a solver failure. '
            r'Both labels apply to the entire pair of replays. ')
    header = [['', ''] + [r'\multicolumn{2}{c}{'+api+'}' for api in NAMES.values()],
              ['Task', '$N$'] + ['C', 'S']*3]
    lines = []
    for task, window in [('baseline','updates'),('stress','updates'),
                         ('stress','jump'), ('stress','between'),
                         ('trot','updates'),('trot','at')]:
        if lines:
            lines.append(None)
        for n in HORIZONS:
            label = {'jump':'At target change', 'between':'Between changes',
                     'at':'At switch'}.get(window, SCENARIOS[task])
            row = [label if n == 10 else '', str(n)]
            for api in NAMES:
                for form in FORMS:
                    row.append(ratio_cell((task, n, form, api, window, 'reset','warm'),
                                          ratios, paths))
            lines.append(row)
    save(out, 'dynamic-replay',
         'Median reset to warm time ratios for the three persistent solver APIs. '
         'Values above one favor reusing the previous iterate or active set.',
         header, lines, note +
         'Each replay starts with one initialization and 59 updates. '
         'Force-limit updates comprise nine target changes and 50 intermediate steps per seed. '
         'The last block uses only the nine current-support switches per seed.', fingerprint)

    header = [['', ''] + [r'\multicolumn{2}{c}{'+title+'}'
                         for title in ('Generic','Setup','Iterate')],
              ['Task', '$N$'] + ['C', 'S']*3]
    lines = []
    for task, label in SCENARIOS.items():
        if lines:
            lines.append(None)
        for n in HORIZONS:
            row = [label if n == 10 else '', str(n)]
            for api, a, b in [('osqp_generic','cold','guess'),
                              ('osqp','cold','reset'), ('osqp','reset','warm')]:
                for form in FORMS:
                    row.append(ratio_cell((task,n,form,api,'updates',a,b), ratios, paths))
            lines.append(row)
    save(out, 'dynamic-osqp',
         'OSQP time ratios for a generic initial value, a persistent workspace '
         'and a retained iterate under the same requested stopping settings.',
         header, lines, note.replace(' DAQP uses dense storage for both.', '') +
         r'Generic divides the fresh call time by the time with a primal guess. '
         r'Setup divides cold by reset. Iterate divides reset by warm.', fingerprint)
    lines = []
    for task, label in SCENARIOS.items():
        if lines:
            lines.append(None)
        for api, name in NAMES.items():
            for form in FORMS:
                a = paths[task, 40, form, api, 'reset']
                b = paths[task, 40, form, api, 'warm']
                if a['n'] != 180 or b['n'] != 180:
                    raise ValueError('incomplete coverage')
                row = [label if api == 'daqp' and form == 'condensed' else '',
                       name + (' C' if form == 'condensed' else ' S')]
                for key in ('success','passes','above30_ms'):
                    row.extend([str(a[key]), str(b[key])])
                lines.append(row)
    header = [['', '']+[r'\multicolumn{2}{c}{'+v+'}' for v in
                        ('Solved','Passed','Late')], ['Task','API']+['R','W']*3]
    save(out, 'dynamic-counts',
         r'Coverage and observed delays at $N=40$ for 180 attempted calls per path.',
         header, lines,
         r'C and S denote condensed and sparse formulations. R and W denote '
         r'persistent reset and warm policies. Solved requires the declared successful '
         r'status and a finite primal vector. Passed additionally requires the external '
         r'cost and feasibility screen. Late counts API calls taking more than 30\,ms '
         r'regardless of status. Counts include the initial solve for each seed.', fingerprint)


def main():
    args = argparse.ArgumentParser(description=__doc__)
    args.add_argument('summary', type=Path)
    args.add_argument('--out', type=Path, required=True)
    a = args.parse_args()
    export(a.summary, a.out)


if __name__ == '__main__':
    main()
