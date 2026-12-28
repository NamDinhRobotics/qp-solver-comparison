#!/usr/bin/env python3
"""Export publication tables from an audited, complete paced native campaign."""
import argparse
import csv
from collections import Counter, defaultdict
from dataclasses import dataclass
import hashlib
import json
import math
from pathlib import Path
import statistics as st


HORIZONS = (*range(8, 25), 30, 40)
EXAMPLES = (10, 14, 20, 30, 40)
MODES = (('prepared', 'Prepared'), ('cached', 'Cached'), ('rebuild', 'Rebuilt'))
ARMS = ((0, 'qpmad'), (0, 'eiquadprog'), (40, 'PIQP_sparse'), (40, 'qpSWIFT_sparse'),
        (40, 'eiquadprog'), (40, 'qpOASES_hot'))
NAMES = {'qpmad': 'qpmad', 'eiquadprog': 'eiquadprog', 'PIQP_sparse': 'PIQP',
         'qpSWIFT_sparse': 'qpSWIFT', 'qpOASES_hot': 'qpOASES hot'}
SPARSE = {'PIQP_sparse': 'P', 'qpSWIFT_sparse': 'S'}
DENSE = {'PIQP_dense': 'P', 'qpOASES_mpc': 'O', 'qpmad': 'Q', 'eiquadprog': 'E'}
BACKGROUND = {0: 'Default', 128: 'Default, inactive', 1023: 'MPC', 895: 'MPC, lower'}
DASH = '---'
CPU_GROUP = {'sweep':'sweep', 'ablate':'ablate', 'tail-fast':'tails', 'tail-hot':'tails'}
TABLE_GROUP = {'native-ratios':'sweep', 'native-costs':'sweep', 'native-options':'ablate',
               'native-toggles':'ablate', 'native-tails':'tails', 'native-blocks':'tails'}


def require(condition, message):
    if not condition:
        raise ValueError(message)


def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def index(rows, key):
    result = {}
    for row in rows:
        k = key(row)
        require(k not in result, f'duplicate table key {k}')
        result[k] = row
    return result


def number(v, places=3):
    """Keep small positive values distinct from measured zeros."""
    if v is None or v == '':
        return DASH
    x = float(v)
    require(math.isfinite(x) and x >= 0, 'invalid duration or ratio')
    if 0 < x < 10**(-places):
        return f'$<{10**(-places):.{places}f}$'
    return f'{x:.{places}f}'


def ratio(v):
    if v is None or v == '':
        return DASH
    x = float(v)
    if x != 1. and round(x, 3) == 1.:
        return '$<1$' if x < 1. else '$>1$'
    return number(x, 3 if x < 10. else 2)


def task(arm):
    n, method = arm
    return ['MPC' if n else 'WBC', NAMES[method]]


@dataclass
class Evidence:
    summary: dict
    cases: dict
    curves: dict
    settings: dict
    toggles: dict
    fields: list
    blocks: dict
    audit_hash: str
    summary_hash: str


def cpu_assignment(summary):
    """Recheck CPU labels from guards and recorded affinity before typesetting."""
    declared = summary.get('cpu_map')
    policy = summary.get('cpu_policy', 'single')
    require(policy in ('single','explicit'), 'unknown CPU policy')
    if 'cpu_policy' in summary or 'cpu_map' in summary:
        require(isinstance(declared,dict) and set(declared)==set(CPU_GROUP.values()),
                'missing or extra CPU group')
        require(all(type(cpu) is int and cpu>=0 for cpu in declared.values()),
                'invalid CPU declaration')
    else:
        require(policy=='single', 'missing explicit CPU map')
    actual = {}
    for rec in summary['recordings']:
        require(rec['phase'] in CPU_GROUP, 'unrecognized recording phase')
        group = CPU_GROUP[rec['phase']]
        cpu = rec['guard'].get('cpu')
        require(rec['guard']['state']=='eligible' and type(cpu) is int and cpu>=0 and
                rec['environment']['affinity']==[cpu], 'recorded guard or affinity mismatch')
        require(actual.setdefault(group,cpu)==cpu, 'mixed CPUs within '+group)
        if declared is not None:
            require(declared[group]==cpu, 'CPU map conflicts with guard for '+group)
            require(all(rec[k]==summary[k] for k in ('binary','run','pace')),
                    'mixed binary, run or release policy')
    require(actual, 'no processor observations')
    if policy=='single':
        require(len(set((declared or actual).values()))==1,'multiple CPUs without an explicit map')
    return actual


def read_evidence(source):
    source = Path(source)
    source = source/'summary.json' if source.is_dir() else source
    root = source.parent
    require(source.name == 'summary.json', 'expected native summary.json')
    checks = root/'SHA256SUMS'
    approved = set()
    for line in checks.read_text().splitlines():
        fingerprint, name = line.split()
        require(Path(name).name == name and name not in approved, 'invalid checksum list')
        require(digest(root/name) == fingerprint, 'analysis hash mismatch for '+name)
        approved.add(name)
    needed = {'summary.json', 'build.json', 'cases.json', 'settings.csv', 'contrasts.csv',
              'crossover.csv', 'tail_blocks.csv', 'deadlines.csv'}
    require(needed <= approved, 'incomplete analysis or missing pace diagnostics')
    summary = json.loads(source.read_text())
    require(summary['schema'] == 1, 'unsupported summary')
    build = json.loads((root/'build.json').read_text())
    fields = [r['option'] for r in sorted(build['options'], key=lambda t:t['bit'])]
    require(len(set(fields)) == 10 and fields[7] == 'initialStatusBounds', 'preset layout')
    cases = json.loads((root/'cases.json').read_text())
    assignment = cpu_assignment(summary)
    labeled = 'cpu_map' in summary
    if labeled:
        require(summary['binary']==build['binary'], 'binary metadata mismatch')
        for phase, items in cases.items():
            require(all(r['cpu']==assignment[CPU_GROUP[phase]] for r in items), 'case CPU mismatch')
        for records,group in [('deadlines','tails'),('cooldown','tails'),
                              ('key_options','ablate'),('crossings','sweep'),('paired_forces','sweep')]:
            require(all(r['cpu']==assignment[group] for r in summary.get(records,[])),
                    'unmatched CPU label for '+records)
    def rows(name):
        with (root/name).open(newline='') as f:
            records = list(csv.DictReader(f))
        if labeled:
            group = {'crossover.csv':'sweep', 'settings.csv':'ablate',
                     'contrasts.csv':'ablate','tail_blocks.csv':'tails'}[name]
            require(all(r['cpu']==str(assignment[group]) for r in records), 'CPU mismatch in '+name)
        return records
    curves = index(rows('crossover.csv'), lambda r:(int(r['n']), r['mode'], r['pool'],
                                                   r['screen'], r['alternate_yaw']))
    settings = index(rows('settings.csv'), lambda r:(int(r['n']), int(r['mask'])))
    toggles = index(rows('contrasts.csv'), lambda r:(int(r['n']), int(r['base_mask']), r['toggle']))
    blocks = defaultdict(list)
    for row in rows('tail_blocks.csv'):
        blocks[int(row['n']), row['method']].append(row)
    for arm in blocks:
        blocks[arm].sort(key=lambda r:int(r['block']))
    return Evidence(summary, cases, curves, settings, toggles, fields, blocks,
                    digest(checks), digest(source))


def check_complete(data):
    s = data.summary
    require(not s['smoke'] and not s['missing'], 'publication tables reject smoke or partial runs')
    require(s['pace'] in ('periodic', 'recovery'), 'paced campaign required')
    require(s['recordings'] and all(r['guard']['state'] == 'eligible' for r in s['recordings']),
            'recording outside guard')
    require({r['phase'] for r in s['recordings']}==set(CPU_GROUP), 'missing guarded phase')
    cpu_assignment(s)
    groups = {'sweep': (6210, 2484), 'ablate': (240, 80),
              'tail-fast': (50000, 15), 'tail-hot': (10000, 4)}
    for phase, target in groups.items():
        tally = s['counts'][phase]
        require((tally['measured'], tally['prelude_calls']) == target, 'coverage '+phase)
        for k, v in tally.items():
            observed = sum(g[k] for x in data.cases[phase] for g in x['groups'])
            require(v == observed, 'inconsistent '+phase+' '+k)
    expected = [(n, i, 0.) for n in HORIZONS for i in range(3)]
    expected.extend((n, i, yaw) for n in (10,14,20,40) for i,yaw in enumerate((-.12,.09,.15)))
    actual = [(r['n'],r['seed'],r['yaw']) for r in data.cases['sweep']]
    require(Counter(expected) == Counter(actual), 'incomplete native sweep')
    settings = {(n,base^(1<<i)) for n in (10,40) for base in BACKGROUND for i in range(10)}
    toggles = {(n,base,field) for n in (10,40) for base in BACKGROUND for field in data.fields}
    require(set(data.settings) == settings and set(data.toggles) == toggles,
            'incomplete option design')
    require(all(int(v['calls'])==3 for v in data.settings.values()), 'option sample size')
    require(len(data.curves) == 23*3*3*3, 'incomplete formulation analysis')
    require(set(data.blocks) == set(ARMS), 'missing or duplicate tail arms')
    require({(s['n'], s['groups'][0]['method']) for phase in ('tail-fast','tail-hot')
             for s in data.cases[phase]} == set(ARMS), 'tail path mismatch')
    dead = index(s['deadlines'], lambda r:(r['n'],r['method']))
    require(set(dead) == set(ARMS), 'tail coverage')
    cooled = index(s['cooldown'], lambda r:(r['n'],r['method'],r['subset']))
    for arm in ARMS:
        blocks = data.blocks[arm]
        require([int(r['block']) for r in blocks] == list(range(100)), 'block coverage')
        require(all(int(r['calls']) == 100 for r in blocks), 'block size')
        for src, dst in [('attempts','attempted'),('passed','passed'),('total_over','over'),
                         ('miss_or_unusable','miss_or_unusable')]:
            require(sum(int(r[src]) for r in blocks) == dead[arm][dst], 'block count mismatch')
        if arm[0]:
            for k, v in [('first_after_break',99), ('other',9901)]:
                require(cooled[(*arm, k)]['calls'] == v, 'incorrect cooling partition')
    for item in data.cases['tail-fast']+data.cases['tail-hot']:
        g, = item['groups']
        require(g['measured'] == 10000, 'incomplete tail')
        require([r['index'] for r in item['startup']] == list(range(-g['prelude_calls'], 0)),
                'startup indices')


@dataclass
class Table:
    key: str
    title: str
    layout: str
    header: list
    rows: list
    note: str

    def render(self, data):
        cpu = cpu_assignment(data.summary)[TABLE_GROUP[self.key]]
        title = self.title.rstrip('.') + f' (Linux logical CPU~{cpu}).'
        def line(cells):
            if cells is None:
                return r'\midrule'
            require(len(cells) == len(self.layout), 'column count '+self.key)
            return ' & '.join(cells)+r' \\'
        # Bound overly wide tables by the current column width. Short tables
        # keep their original font size. No additional LaTeX packages are needed
        # beyond graphicx and booktabs in the manuscript.
        return '\n'.join([
            '% Native analysis SHA-256 '+data.audit_hash,
            '% Native summary SHA-256 '+data.summary_hash,
            r'\begin{table}[tbp]', r'\centering\small',
            r'\caption{'+title+'}', r'\label{tab:'+self.key+'}',
            r'\setlength{\tabcolsep}{3pt}',
            r'\setbox0=\hbox{%', r'\begin{tabular}{@{}'+self.layout+r'@{}}',
            r'\toprule', line(self.header), r'\midrule',
            *[line(row) for row in self.rows],
            r'\bottomrule', r'\end{tabular}}%',
            r'\noindent\ifdim\wd0>\linewidth\resizebox{\linewidth}{!}{\box0}\else\box0\fi',
            r'\par\smallskip', r'\begin{minipage}{.97\linewidth}\footnotesize',
            self.note, r'\end{minipage}', r'\end{table}', ''])


def curve(data, n, mode, pool):
    return data.curves[n, mode, pool, 'primary', 'False']


def ratio_table(data):
    rows = []
    for n in HORIZONS:
        if not any(r['n']==n and not r['yaw'] for r in data.cases['sweep']):
            continue
        source = [curve(data, n, mode, pool) for mode, pool in
                  [('prepared','piqp_only'),('prepared','before'),('prepared','after'),
                   ('cached','after'),('rebuild','after')]]
        values = [ratio(r['sparse_over_condensed']) if int(r['paired']) == 3 else DASH for r in source]
        r = source[2]
        span = (ratio(r['minimum'])+'--'+ratio(r['maximum'])) if int(r['paired']) == 3 else DASH
        rows.append([str(n), *values[:3], span, *values[3:]])
    return Table('native-ratios',
        'Sparse to condensed time ratios on the nominal MPC inputs in the native interface.',
        'rrrrcrr', ['$N$', 'PIQP', 'Base', 'Expanded', 'Seed range', 'Cached', 'Rebuilt'], rows,
        r'Ratios below one favor sparse storage. The first three ratios use prepared matrices. '
        r'PIQP compares the same solver across forms. Base includes sparse PIQP and qpSWIFT '
        r'and condensed PIQP and qpOASES with the MPC preset. Expanded adds qpmad and '
        r'eiquadprog to the condensed candidates. The range is for Expanded. Cached and '
        r'Rebuilt use the expanded candidates with online assembly. For each seed we divide '
        r'the fastest eligible sparse median by its condensed counterpart. Each reported ratio '
        r'is the median of the three paired ratios. A dash indicates incomplete pairing.')


def winning_times(data, n, mode):
    cells = sorted((r for r in data.cases['sweep'] if r['n']==n and not r['yaw']),
                   key=lambda r:r['seed'])
    r = curve(data,n,mode,'after')
    pairs = []
    for item in cells:
        available = {g['method']:g for g in item['groups'] if g['mode']==mode and g['eligible']}
        chosen = []
        for roster in (SPARSE, DENSE):
            k = min((m for m in roster if m in available),
                    key=lambda m:(available[m]['total_ms']['median'],m), default=None)
            if k is None:
                break
            g = available[k]
            chosen.append((roster[k],g['total_ms']['median'],g['build_ms']['median']))
        if len(chosen)==2:
            pairs.append(chosen)
    require(len(pairs)==int(r['paired']), 'paired seed mismatch')
    if len(pairs)!=3:
        return [DASH]*7
    values = []
    for i,field in enumerate(('sparse_ms','condensed_ms')):
        methods, totals, assembly = zip(*(pair[i] for pair in pairs))
        elapsed = st.median(totals)
        require(math.isclose(elapsed,float(r[field]),rel_tol=1e-12),'winning time mismatch')
        values.extend([r'\texttt{'+''.join(methods)+'}',number(elapsed),
                       number(1e3*st.median(assembly),2) if mode!='prepared' else DASH])
    observed = st.median(s[1]/c[1] for s,c in pairs)
    require(math.isclose(observed,float(r['sparse_over_condensed']),rel_tol=1e-12),
            'paired ratio mismatch')
    return [*values,ratio(observed)]


def cost_table(data):
    rows = []
    for n in EXAMPLES:
        if not any(r['n']==n and not r['yaw'] for r in data.cases['sweep']):
            continue
        if rows:
            rows.append(None)
        for mode, label in MODES:
            rows.append([str(n) if mode=='prepared' else '', label, *winning_times(data,n,mode)])
    return Table('native-costs',
        'Fastest eligible native MPC paths with and without online assembly.',
        'llcrrcrrr', ['$N$', 'Input', 'S', 'S ms', r'S $\mu$s', 'C', 'C ms', r'C $\mu$s', 'S/C'],
        rows,
        r'S and C denote sparse and condensed forms. Each three-letter entry lists the winning '
        r'paths for seeds 0, 1 and 2 in order. P denotes PIQP, S qpSWIFT, O qpOASES with '
        r'the MPC preset, Q qpmad and E eiquadprog. The ms columns give the median across '
        r'seeds of the winning cold call medians. The $\mu$s columns give the included '
        r'assembly time for those paths. Prepared inputs require no assembly. Cached inputs '
        r'retain matrix operators. Rebuilt inputs start from discrete dynamics. S/C is the '
        r'median of the paired ratios, which can differ from the ratio of the displayed times.')


def setting_codes(s):
    values = {int(k):int(v) for k,v in json.loads(s['codes']).items()}
    require(sum(values.values())==int(s['calls']), 'return code count')
    if len(values)==1:
        return str(next(iter(values)))
    return ', '.join(f'{k} ({count})' for k,count in sorted(values.items()))


def n_wsr(s, spread=False):
    values = {int(k):int(v) for k,v in json.loads(s['nWSR']).items()}
    require(sum(values.values())==int(s['calls']), 'nWSR count')
    available = sorted(k for k,count in values.items() for _ in range(count) if k>=0)
    if len(available)!=int(s['calls']):
        return DASH
    middle = st.median(available)
    require(middle == float(s['nWSR_median']), 'nWSR mismatch')
    cell = f'{middle:g}'
    if spread and available[0] != available[-1]:
        cell += f' ({available[0]}--{available[-1]})'
    return cell


def option_table(data):
    rows = []
    for n in sorted({n for n, _ in data.settings}):
        if rows:
            rows.append(None)
        for mask, label in BACKGROUND.items():
            if (n,mask) not in data.settings:
                continue
            s = data.settings[n, mask]
            rows.append([str(n) if not rows or rows[-1] is None else '', label, str(mask), number(s['api_ms']),
                         number(s['total_ms']), n_wsr(s,True), setting_codes(s),
                         s['passes']+'/'+s['calls']])
    return Table('native-options',
        'qpOASES cold starts with the two presets and both changes to the initial bound status.',
        'rlrrrrcr', ['$N$', 'Configuration', 'Mask', 'API ms', 'Total ms', 'nWSR', 'Code', 'Pass'],
        rows,
        r'Each row uses the same seed and three measured attempts. API denotes '
        r'\texttt{init}. Total includes preparation of the solver inputs, construction, primal '
        r'retrieval and destruction. Times and working-set recalculations (nWSR) are medians. '
        r'Parentheses give the nWSR range when it varies, or frequencies for mixed return '
        r'codes. Code 0 denotes success. Pass requires the external numerical checks. '
        r'Each mask bit selects the MPC value of one field. Bit 7 changes '
        r'\texttt{initialStatusBounds} from lower to inactive. The input nWSR budget is 10,000.')


def toggle_table(data):
    rows = []
    for i,field in enumerate(data.fields):
        values = []
        for n in (10,40):
            for base in (0,1023):
                if (n,base,field) not in data.toggles:
                    values.append(DASH)
                    continue
                v = data.toggles[n, base, field]
                mask = base^(1<<i)
                require(int(v['new_mask'])==mask, 'unexpected toggle direction')
                before = data.settings[n,base]
                after = data.settings[n,mask]
                if v['valid']=='True':
                    r = float(before['total_ms'])/float(after['total_ms'])
                    require(math.isclose(r,float(v['total_base_over_new']),rel_tol=1e-12),
                            'inconsistent option timing')
                    cell = ratio(r)
                else:
                    require(v['valid']=='False' and not v['total_base_over_new'], 'toggle validity')
                    cell = DASH
                values.append(cell+' ['+n_wsr(after)+']')
        rows.append([str(i),r'\texttt{'+field+'}',*values])
    return Table('native-toggles',
        'Single-setting changes to qpOASES in both directions on nominal condensed MPC.',
        'rlrrrr', ['Bit','Field','D, 10','M, 10','D, 40','M, 40'],rows,
        r'D starts from the default configuration and substitutes the MPC value of the '
        r'indicated field. M starts from the MPC configuration and restores the default '
        r'value. The number after D or M is the horizon. Each entry gives the ratio of the '
        r'initial to the modified median total time and the modified median nWSR in brackets. '
        r'A value above one favors the change. A dash suppresses ratios for an ineligible '
        r'pair. The effects are conditional on the other nine settings.')


def tail_table(data):
    dead = index(data.summary['deadlines'],lambda r:(r['n'],r['method']))
    rows = []
    for arm in ARMS:
        r = dead[arm]
        if arm == ARMS[2]:
            rows.append(None)
        rows.append([*task(arm), str(r['attempted']), str(r['passed']),
                     *[number(r['total_ms_'+k]) for k in ('median','p99','p999','max')],
                     str(r['over']), str(r['miss_or_unusable'])])
    hot, = data.cases['tail-hot']
    init, first = hot['startup'][:2]
    prelude = ''
    if init['total_ms'] is not None and first['total_ms'] is not None:
        prelude = (r'The separate qpOASES initialization and first perturbed warmup took '
                   +number(init['total_ms'])+' and '+number(first['total_ms'])+r'\,ms, respectively.')
    else:
        prelude = 'The qpOASES startup sequence was incomplete.'
    return Table('native-tails',
        'Native service times in milliseconds for 10,000 scheduled calls per path.',
        'llrrrrrrrr',
        ['Task','Path','Tried','Pass','Median','p99','p99.9','Max','Late','Union'], rows,
        r'PIQP and qpSWIFT use sparse MPC. The other MPC paths are condensed. All MPC '
        r'paths use $N=40$. Only qpOASES retains solver state and receives changing linear '
        r'terms. Times include all attempted calls and exclude scheduled waits. Pass requires '
        r'eligibility on the current problem. Late counts observed times above 1\,ms for WBC '
        r'or 30\,ms for MPC. Union counts each late, failed, numerically rejected or skipped '
        r'call once. The empirical upper quantiles use ranks 9,900 and 9,990 for 10,000 '
        r'attempts. '+prelude)


def governor_note(data):
    # A guard can cover multiple arms. Count each monitored interval once.
    guards = {r['guard']['load_sha256']:r['guard'] for r in data.summary['recordings']
              if r['phase'].startswith('tail-')}
    values = list(guards.values())
    modes = sorted(set(r['governor'] for r in values))
    require(all(s.replace('_','').replace('-','').isalnum() for s in modes), 'governor name')
    labels = ', '.join(r'\texttt{'+s.replace('_',r'\_')+'}' for s in modes)
    count = sum(r['measured_samples'] for r in values)
    low = min(r['observed_cpu_kHz'][0] for r in values)/1e6
    high = max(r['observed_cpu_kHz'][-1] for r in values)/1e6
    governor = 'Linux governor mode was ' if len(modes)==1 else 'Linux governor modes were '
    return (r'The recorded '+governor+labels+r'. Across '
            +str(count)+r' guard samples taken at 5\,s intervals, the reported CPU frequency '
            r'ranged from '+number(low)+' to '+number(high)+r'\,GHz. Samples can fall in waits. '
            r'These observations do not identify a causal governor effect or a worst-case bound.')


def block_table(data):
    cooled = index(data.summary['cooldown'],lambda r:(r['n'],r['method'],r['subset']))
    rows = []
    for arm in ARMS:
        if arm == ARMS[2]:
            rows.append(None)
        blocks = data.blocks[arm]
        ms = [float(v['total_ms_median']) if v['total_ms_median'] else None for v in blocks]
        known = [v for v in ms if v is not None]
        low, high = min(known,default=None), max(known,default=None)
        post = [number(cooled[(*arm,k)]['total_ms_median']) if (*arm,k) in cooled else DASH
                for k in ('first_after_break','other')]
        rows.append([*task(arm),str(len(known)),number(ms[0]),number(ms[-1]),
                     number(low),number(high),*post])
    extra = (r'The recovery profile also requires a spacing of at least twice the preceding '
             r'call time. ') if data.summary['pace']=='recovery' else ''
    return Table('native-blocks',
        'Variation across successive blocks and after scheduled breaks in the latency trials.',
        'llrrrrrrr', ['Task','Path','Blocks','First','Last','Min','Max','After','Other'],rows,
        r'First, last, minimum and maximum refer to medians of successive blocks of 100 '
        r'scheduled calls in ms. Blocks gives the number with at least one observed time. '
        r'After is the '
        r'median of the 99 MPC calls immediately following a 750\,ms break. Other covers '
        r'the remaining 9,901 MPC releases. WBC has no cooling breaks. '+extra+governor_note(data))


def export(source, out):
    data = read_evidence(source)
    check_complete(data)
    rendered = {}
    for build in (ratio_table,cost_table,option_table,toggle_table,tail_table,block_table):
        table = build(data)
        rendered[table.key+'.tex'] = table.render(data)
    out = Path(out)
    out.mkdir(exist_ok=False)
    for name, content in sorted(rendered.items()):
        with (out/name).open('x') as f:
            f.write(content)
    with (out/'SHA256SUMS').open('x') as f:
        for name in sorted(rendered):
            f.write(digest(out/name)+'  '+name+'\n')
    return sorted(rendered)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('summary', type=Path, help='native analysis directory or its summary.json')
    parser.add_argument('--out', type=Path, required=True, help='new directory for TeX tables')
    args = parser.parse_args()
    print('\n'.join(export(args.summary, args.out)))


if __name__=='__main__':
    main()
