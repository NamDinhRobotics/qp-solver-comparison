"""Counterbalanced WBC cadence sensitivity at one unchanged Linux governor.

Use the same build and environment as revision.native. From the repository root,
run each guard separately. Existing directories and old observations are preserved.

    python -B -m revision.cadence --plan
    for r in 1 2 3 4; do
        python -B -m revision.guard "$work/cadence-$r" \
            python -B -m revision.cadence --run "$r" || break
    done
    python -B -m revision.cadence --verify "$work"/cadence-{1,2,3,4} \
        --out "$work/cadence-analysis"

The solver paths are fresh native calls on the same seed-0 WBC problem.
Only the release profile is varied. Each guard has four distinct processes,
each with three warmups and 10,000 measured releases. No frequency, governor or
power-control setting is changed. Every reported ratio is periodic / continuous.
Guard samples cover the whole run, including waits between releases.
"""
import argparse
from collections import Counter
from datetime import datetime
import itertools
import json
import os
from pathlib import Path
import statistics as st
import subprocess
import sys


SOLVERS = ('qpmad', 'eiquadprog')
PACES = ('periodic', 'continuous')
RUNS = (1, 2, 3, 4)
ARMS = tuple((slot, pace) for pace in PACES for slot in (0, 1))
# Williams square. Each treatment appears once per ordinal position and each
# ordered pair of distinct treatments occurs once in adjacent positions.
ORDER = ((0, 1, 3, 2), (1, 2, 0, 3), (2, 3, 1, 0), (3, 0, 2, 1))
QUANTILES = ('median', 'p99', 'p999', 'max')


def require(condition, message):
    if not condition:
        raise ValueError(message)


def jobs(run):
    require(run in RUNS, 'run 1, 2, 3 or 4 required')
    result = []
    for i in ORDER[run - 1]:
        slot, pace = ARMS[i]
        args = ['-m', 'revision.native', '--phase', 'tail-fast', '--slot', str(slot),
                '--run', str(run), '--pace', pace]
        result.append([SOLVERS[slot]+'-'+pace, args])
    return result


def validate_design():
    base = list(range(4))
    for sequence in (*ORDER, *zip(*ORDER)):
        require(sorted(sequence) == base, 'unbalanced run or position')
    edges = Counter((a, b) for row in ORDER for a, b in zip(row, row[1:]))
    require(edges == Counter(itertools.permutations(base, 2)), 'unbalanced previous treatment')
    require(set(ARMS) == set(itertools.product(range(2), PACES)), 'treatment coverage')


def load(path):
    return json.loads(path.read_text())


def collect(run, out):
    # Match revision.batch so the existing native audit also verifies each job.
    require(out.name == 'data' and (out.parent/'begin.json').is_file(),
            'launch with revision.guard and let it append --out')
    start = load(out.parent/'begin.json')
    require(start['state']=='waiting' and start['argv'][-4:]==['-m','revision.cadence','--run',str(run)],
            'unexpected guard command')
    require(sys.platform=='linux' and os.sched_getaffinity(0)=={start['cpu']},
            'guard CPU affinity')
    plan = jobs(run)
    out.mkdir()
    with (out/'plan.json').open('x') as f:
        json.dump(plan, f, indent=2)
        f.write('\n')
    for name, args in plan:
        print('cadence', run, name, flush=True)
        subprocess.run([sys.executable, *args, '--out', str(out/name)], check=True)


def accepted(path):
    """Accept the guard root, its selected attempt or its data directory."""
    if path.name=='data' and (path/'plan.json').is_file():
        path = path.parent
    if (path/'accepted.txt').is_file():
        which = (path/'accepted.txt').read_text().strip()
        require(which.startswith('try-') and which[4:].isdigit(), 'bad accepted attempt')
        path = path/which
    if (path.parent/'accepted.txt').is_file():
        require((path.parent/'accepted.txt').read_text().strip()==path.name,
                'attempt not selected by guard')
    decision = load(path/'decision.json')
    require(decision['state']=='eligible' and decision['exit_code']==0, 'excluded guard')
    require(decision['argv'][-4:-1]==['-m','revision.cadence','--run'], 'wrong guard command')
    run = int(decision['argv'][-1])
    require(run in RUNS and load(path/'data/plan.json') == jobs(run), 'job order or arguments')
    return run, path, decision


def report_group(raw, rec):
    """Check every vector against the independently refined WBC reference."""
    from .native.quality import case, screen, quantiles
    from supplementary.common import fingerprint
    import numpy as np

    item, metrics = case(raw, rec)
    g, = item['groups']
    problem = fingerprint(*(raw[k] for k in ('P','q','A','b','G','h')))
    rows = raw['rows']
    measured = rows['index'] >= 0
    observed = rows['total_ns'] >= 0
    passed = screen(metrics, len(rows))
    late = rows['total_ns'] > 1_000_000
    blocks = []
    for block in np.unique(rows['index'][measured]//100):
        selected = (rows['index']//100) == block
        latency = quantiles(rows['total_ns'][selected & observed]/1e6)
        blocks.append(dict(block=int(block), count=int(selected.sum()),
                           attempted=int((selected & observed).sum()),
                           passed=int((selected & passed).sum()),
                           late=int((selected & observed & late).sum()),
                           median_ms=latency.get('median'), max_ms=latency.get('max')))
    for src, dst in [('count','measured'), ('attempted','attempted'),
                     ('passed','pass_count'), ('late','total_over')]:
        require(sum(b[src] for b in blocks)==g[dst], 'block totals '+src)
    schedule = None
    if 'schedule_ns' in raw:
        cadence = raw['schedule_ns']
        require(np.all(cadence[measured,0]==1_000_000), 'expected 1 ms WBC target')
        require(np.all(cadence[1:,1]>=rows['total_ns'][:-1]), 'overlapping calls')
        schedule = quantiles(cadence[measured,1]/1e6)
    return dict(problem_sha256=problem, reference=item['reference'], group=g,
                release_intervals_ms=schedule), blocks


def audit_run(path):
    from .native import analyze
    from .native.design import digest

    run, trial, decision = accepted(path)
    require(decision['source']['revision/cadence.py']==digest(Path(__file__)),
            'cadence script differs from the guarded version')
    require(load(trial/'begin.json')['source']==decision['source'], 'guard source mismatch')
    start = datetime.fromisoformat(decision['launch'])
    end = datetime.fromisoformat(decision['ended'])
    prior = start
    guard = None
    responses = []
    all_blocks = []
    for position, (name, _) in enumerate(jobs(run), 1):
        slot, pace = ARMS[ORDER[run-1][position-1]]
        d, meta, current = analyze.resolve(trial/'data'/name, False)
        if guard is None:
            guard = current
        require(current==guard, 'mixed guard within a run')
        require(meta['phase']=='tail-fast' and meta['run']==run and meta['slot']==slot and
                meta['pace']==pace and not meta['smoke'], 'unplanned WBC call')
        require((meta['schedule'] is None)==(pace=='continuous'), 'cadence metadata')
        created = datetime.fromisoformat(meta['created_utc'])
        finished = datetime.fromisoformat(meta['completed_utc'])
        require(prior<=created<=finished<=end, 'job order or guard window')
        prior = finished
        (rec, raw), = analyze.raw_cases(d, meta)
        require(rec['n']==0 and rec['seed']==0 and rec['yaw']==0 and rec['slot']==slot,
                'unexpected WBC input')
        stats, blocks = report_group(raw, rec)
        g = stats['group']
        require(g['method']==SOLVERS[slot] and g['mode']=='fixed_tail' and g['deadline_ms']==1,
                'unexpected solver or budget')
        require(g['measured']==10000 and g['prelude_calls']==3 and len(blocks)==100 and
                all(b['count']==100 for b in blocks), 'incomplete WBC tail')
        identify = dict(run=run, position=position, solver=SOLVERS[slot], pace=pace)
        all_blocks.extend(dict(**identify, **b) for b in blocks)
        responses.append(dict(**identify, **stats, created_utc=meta['created_utc'],
                              completed_utc=meta['completed_utc'], binary=meta['build']['binary'],
                              environment=meta['environment'], manifest_sha256=digest(d/'manifest.json'),
                              archive_sha256=rec['sha256'], input_sha256=rec['input_sha256']))
    record = dict(run=run, trial=trial.name, launched=decision['launch'], ended=decision['ended'],
                  guard=guard, plan_sha256=digest(trial/'data/plan.json'),
                  order=[name for name, _ in jobs(run)])
    return record, responses, all_blocks


def across(values):
    """Descriptive run-level summary. A missing run suppresses the aggregate."""
    valid = [v for v in values if v is not None]
    result = dict(runs=len(valid), median=None, minimum=None, maximum=None)
    if len(valid)==len(RUNS):
        result.update(median=st.median(valid), minimum=min(valid), maximum=max(valid))
    return result


def summarize(items):
    pairs = []
    aggregate = {}
    by_arm = {}
    by_key = {(r['run'], r['solver'], r['pace']):r for r in items}
    require(len(by_key)==len(items)==16, 'duplicate or missing treatment')
    for solver in SOLVERS:
        current = []
        for run in RUNS:
            p, c = (by_key[run,solver,k] for k in PACES)
            pg, cg = p['group'], c['group']
            valid = pg['eligible'] and cg['eligible']
            row = dict(run=run, solver=solver, eligible=valid, periodic_position=p['position'],
                       continuous_position=c['position'])
            for q in QUANTILES:
                x, y = pg['total_ms'].get(q), cg['total_ms'].get(q)
                row['periodic_'+q+'_ms'] = x
                row['continuous_'+q+'_ms'] = y
                row[q+'_ratio'] = x/y if valid else None
            current.append(row)
        pairs.extend(current)
        aggregate[solver] = {q:across([r[q+'_ratio'] for r in current]) for q in QUANTILES}
        for pace in PACES:
            groups = [by_key[run,solver,pace]['group'] for run in RUNS]
            totals = {k:sum(g[k] for g in groups) for k in
                      ('measured','attempted','successful','pass_count','prelude_calls',
                       'prelude_pass','total_over','miss_or_unusable')}
            quantiles = {q:across([g['total_ms'].get(q) for g in groups]) for q in QUANTILES}
            by_arm[solver+'-'+pace] = dict(counts=totals, total_ms=quantiles)
    return pairs, aggregate, by_arm


def verify(paths, out):
    from .native import analyze, design, quality
    from supplementary import quiet

    require(len(paths)==4 and not out.exists(), 'four paths and a new output directory required')
    guards, items, blocks = [], [], []
    for path in paths:
        print('Verifying', path, flush=True)
        record, rows, pieces = audit_run(path)
        guards.append(record)
        items.extend(rows)
        blocks.extend(pieces)
    guards.sort(key=lambda r:r['run'])
    require([r['run'] for r in guards]==list(RUNS), 'each of runs 1 to 4 is required once')
    require(len({r['guard']['decision_sha256'] for r in guards})==4, 'duplicate guard')
    require(len({(r['guard']['cpu'],r['guard']['governor']) for r in guards})==1,
            'mixed core or governor across guards')
    windows = sorted((datetime.fromisoformat(r['launched']),datetime.fromisoformat(r['ended']))
                     for r in guards)
    require(all(a[1]<=b[0] for a,b in zip(windows,windows[1:])), 'overlapping guards')
    items.sort(key=lambda r:(r['run'],r['position']))
    blocks.sort(key=lambda r:(r['run'],r['position'],r['block']))
    require(len({r['archive_sha256'] for r in items})==16, 'duplicate recordings')
    require(len({r['problem_sha256'] for r in items})==1, 'different physical QPs')
    require(len({r['binary'] for r in items})==1, 'mixed native binaries')
    require(all(r['environment']==items[0]['environment'] for r in items), 'machine or packages changed')
    for solver in SOLVERS:
        require(len({r['input_sha256'] for r in items if r['solver']==solver})==1,
                'different call plans or inputs for '+solver)
    pairs, ratios, by_arm = summarize(items)
    flat = []
    for r in items:
        g = r['group']
        schedule = r['release_intervals_ms']
        row = {k:r[k] for k in ('run','position','solver','pace')}
        row.update({k:g[k] for k in ('measured','attempted','successful','pass_count','prelude_calls',
                                      'prelude_pass','eligible','total_over','miss_or_unusable')})
        row.update({q+'_ms':g['total_ms'].get(q) for q in QUANTILES})
        row.update(release_median_ms=schedule['median'] if schedule else None,
                   objective_max=g['quality_max'].get('relative_objective_distance'),
                   primal_max=g['quality_max'].get('relative_violation'))
        flat.append(row)
    sources = [Path(__file__), Path(analyze.__file__), Path(quality.__file__), Path(design.__file__),
               Path(quiet.__file__), design.REPO/'reference_qp.py']
    report = dict(schema=1, observations=sum(r['measured'] for r in flat),
                  eligible_pairs=sum(r['eligible'] for r in pairs),
                  all_screens_pass=all(r['eligible'] for r in pairs),
                  thresholds=dict(relative_violation=quality.PRIMAL,
                                  relative_objective_distance=quality.OBJECTIVE),
                  estimand='Periodic divided by continuous total service time, paired within guard.',
                  interpretation=[
                      'Each ratio uses two equally sized arms. Above one means longer periodic service.',
                      'Aggregates are medians and observed ranges of four run statistics.',
                      'Any failed screen including a warmup suppresses its pair and four-run ratio.',
                      'Times cover attempted calls including failures. Unavailable steps remain counted.',
                      'The periodic 1 ms target excludes the wait from the service timer.',
                      'The Linux governor was observed without intervention. Frequencies are 5 s guard samples.',
                      'Frequency samples may fall during waits and cannot be assigned to individual solves.',
                      'Cadence, cache residency and CPU state can interact. No causal governor estimate follows.'],
                  guards=guards, arms=by_arm, periodic_over_continuous=ratios,
                  pairs=pairs, observations_by_run=flat, audit_sources={p.name:design.digest(p) for p in sources})
    require(report['observations']==160000 and len(blocks)==1600, 'campaign count mismatch')
    out.mkdir()
    analyze.save(out/'summary.json',report)
    analyze.save(out/'cases.json',items)
    analyze.csvfile(out/'runs.csv',flat)
    analyze.csvfile(out/'pairs.csv',pairs)
    analyze.csvfile(out/'blocks.csv',blocks)
    files = sorted(out.iterdir())
    with (out/'SHA256SUMS').open('x') as f:
        for path in files:
            f.write(design.digest(path)+'  '+path.name+'\n')
    print(json.dumps({k:report[k] for k in ('observations','eligible_pairs','all_screens_pass',
                                            'periodic_over_continuous')}, indent=2))


def main():
    validate_design()
    parser = argparse.ArgumentParser(description=__doc__,formatter_class=argparse.RawDescriptionHelpFormatter)
    modes = parser.add_mutually_exclusive_group(required=True)
    modes.add_argument('--plan', action='store_true', help='print all four job orders without running anything')
    modes.add_argument('--run',type=int,choices=RUNS, help='one run, launched through revision.guard')
    modes.add_argument('--verify',nargs=4,type=Path,metavar='GUARD',help='audit four accepted guard roots')
    parser.add_argument('--out',type=Path,help='new directory, appended by revision.guard for --run')
    args = parser.parse_args()
    if args.plan:
        if args.out is not None:
            parser.error('--plan does not create files')
        print(json.dumps({i:jobs(i) for i in RUNS},indent=2))
        return
    if args.out is None:
        parser.error('--out is required')
    if args.run is not None:
        collect(args.run,args.out)
    else:
        verify(args.verify,args.out)


if __name__=='__main__':
    main()
