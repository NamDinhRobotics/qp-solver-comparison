"""Check historical and validation claims from packaged summaries only.

No solver, clock, source document, external archive or network is required.
Stored interval endpoints and force maxima are checked as published summaries.
"""
import argparse
from collections import Counter
import hashlib
from itertools import product
import json
import math
from pathlib import Path
from statistics import median

ROOT = Path(__file__).resolve().parents[1]
SOLVERS = 'clarabel cvxopt daqp ecos highs osqp piqp proxqp qpalm quadprog scs'.split()
HORIZONS = (10, 20, 30, 40)
SIGMAS = (0., 2e-5, 1e-4, 5e-4, 2e-3)


def check(key, actual, expected):
    if actual != expected:
        raise ValueError(f'{key} expected {expected!r}, got {actual!r}')
    return actual


def inputs():
    docs, hashes = {}, {}
    def read(path, expected=None):
        data = (ROOT/path).read_bytes()
        hashes[path] = hashlib.sha256(data).hexdigest()
        if expected:
            check(path+' SHA-256', hashes[path], expected)
        return data
    legacy = {p:h for h,p in (line.split() for line in
              read('reproducibility/HISTORICAL_ARTIFACT_CHECKSUMS.sha256').decode().splitlines())}
    for name in ('results','warmstart_controlled','cpp_results','matched_tolerance','gpu_floor'):
        docs[name] = json.loads(read(name+'.json',legacy[name+'.json']))
    base = 'supplementary/results/'
    index = json.loads(read(base+'index.json'))
    check('validation numerical audit',index['numerical'],True)
    for name in 'crossover matched interface hotstart structured statistics go2 provenance guards'.split():
        docs[name] = json.loads(read(base+name+'.json',index['sha256'][name+'.json']))
    for name in ('v3','public_inputs'):
        docs[name] = json.loads(read('revision/results/'+name+'.json'))
    return docs, hashes


def historical(d):
    archive = d['results']
    env = archive['env']
    check('Python roster',sorted(env['available_solvers']),SOLVERS)
    check('archive Python, wrapper, repeats',[env[k] for k in ('python','qpsolvers','repeats')],
          ['3.11.18','4.13.0',100])
    versions = dict(osqp='1.1.3',proxsuite='0.8.2',piqp='0.7.0',clarabel='0.11.1',scs='3.3.2',
                    qpalm='1.3.0',ecos='2.0.14',cvxopt='1.3.3',daqp='unknown',quadprog='unknown',highspy='unknown')
    check('archived solver versions',env['versions'],versions)
    g = d['gpu_floor']
    check('GPU probe',[g['gpu'],g['cupy']],['NVIDIA GeForce RTX 4050 Laptop GPU','14.2.0'])
    for item in ('matched_tolerance','warmstart_controlled'):
        host = d[item]['env']
        check(item+' host',[host['platform'].split('-')[0],host['machine'],host['python']],['macOS','arm64','3.11.13'])
    references = {}
    for name, extra in (('sparse_N40',[]),('wbc',['quadprog'])):
        t = d['matched_tolerance'][name]
        vals = t['reference_solvers']
        references[name] = check(name+' consensus',sorted(vals),['clarabel','daqp','piqp']+extra)
        check(name+' consensus mean',sum(vals.values())/len(vals),t['reference'])
    v = d['provenance']['measured']
    check('validation platform',[v['platform'],v['kernel'],v['python'],len(d['guards'])],
          ['Linux','7.0.0-48-generic','3.12.13',6])
    validation = dict(versions,daqp='0.12.1',quadprog='0.1.14',highspy='1.16.1',piqp='0.8.1',
                      proxsuite='0.8.4',numpy='2.5.5',scipy='1.18.1',pin='4.1.0',qpsolvers='4.13.0')
    check('validation versions',{k:v['versions'][k] for k in validation},validation)
    v3 = d['v3']
    counts = [v3['tables'][str(i)]['matched_rows'] for i in range(3,13)]
    check('v3 tables 3-12',counts,[11,11,11,11,4,5,6,6,8,9])
    check('v3 reported row counts',[sum(counts),v3['matched_rows']],[82,82])
    native = {r['solver'].split('_')[0] for r in d['cpp_results']}
    extra = {k.split('_')[0] for k in d['structured']['tables']['N40']}
    roster = sorted(set(SOLVERS) | native | extra)
    check('distinct solvers in archive and validation',[len(set(SOLVERS)|native),len(roster)],[14,16])
    inst = archive['instances']
    check('WBC repetitions',{r['n'] for r in inst['wbc_id']['rows'].values()},{400})
    ratios, fastest = {}, {}
    for n in HORIZONS:
        s,c = (inst[f'srbd_mpc_{form}_N{n}']['rows'] for form in ('sparse','condensed'))
        check(f'N{n} incomplete paths',[(k,r['status']) for xs in (s,c) for k,r in sorted(xs.items())
              if r['status']!='ok'],[('quadprog','error'),('proxqp','not_found')])
        for xs in (s,c):
            check(f'N{n} cold calls',{r['n'] for r in xs.values() if 'n' in r},{100})
        (ts,ss),(tc,sc) = (min((r['median_ms'],k) for k,r in xs.items() if r['status']=='ok') for xs in (s,c))
        check(f'N{n} fastest sparse and condensed',[ss,sc],['piqp','quadprog'])
        fastest[str(n)] = dict(sparse_ms=ts,condensed_ms=tc,sparse_over_condensed=ts/tc)
        ratios[str(n)] = [round(s[k]['median_ms']/c[k]['median_ms'],3)
                          if s[k]['status']==c[k]['status']=='ok' else None for k in SOLVERS]
    check('archive per-solver sparse/condensed ratios',list(ratios.values()),[
        [.281,1.936,3.380,.643,1.440,.674,.373,None,.692,None,.837],
        [.099,1.172,2.663,.331,1.225,.526,.123,None,.305,None,.614],
        [.076,.708,2.121,.152,1.234,.519,.061,None,.255,None,.478],
        [.055,.483,1.874,.089,1.237,.465,.031,None,.190,None,.267]])
    for n, digits, pair in [('10',3,[.707,.409]),('40',2,[3.44,15.52])]:
        check('archive N'+n,[round(fastest[n][k+'_ms'],digits) for k in ('sparse','condensed')],pair)
    return dict(solvers=SOLVERS,all_solvers=roster,ratios=ratios,fastest=fastest,consensus=references,v3_rows_by_table=counts,
                versions=env['versions'],validation_kernel=v['kernel'],validation_versions=validation)


def paired(label, row):
    cells = row['cells']
    check(label+' run/seed matrix',[len(r) for r in cells],[5]*3)
    x = check(label+' pooled median',median(sum(cells,[])),row['median'])
    lo,hi = row['ci95']
    check(label+' positive interval',0<lo<=x<=hi and math.isfinite(hi),True)
    return x,lo,hi


def crossover(d):
    c, public = d['crossover'],d['public_inputs']
    check('G1 cells and measured calls',[c['cells'],public['cells'],c['attempts']],[255,255,255*22*7])
    check('G1 release SHA-256',public['sha256'],'43a47a2f5aad4a75f0876279ab941126768d421df1e209cbd5f20516e1a5ece6')
    curves = {}
    for rule, size in [('complete',8),('screened',5)]:
        fixed = [k for k in SOLVERS if all((r['status'].get('ok',0) if rule=='complete'
                 else r['cells_passing'])==255 for r in (c['totals'][f'{f}_{k}'] for f in ('sparse','condensed')))]
        check(rule+' roster',[fixed,len(fixed)],[c['fixed'][rule],size])
        for which, left in [('available',13),('fixed',9),('build_proxy',22)]:
            key = rule+'_'+which
            data = c['rosters'][key]
            wins = [Counter(),Counter()]
            ratios, uncertain = {}, []
            for n in range(8,25):
                v = data['curve'][str(n)]
                x,lo,hi = paired(f'{key} N{n}',v)
                # Stored condensed/sparse ratios. Reverse the endpoints when inverting.
                ratios[str(n)] = [1/x,1/hi,1/lo]
                check(f'{key} N{n} ordering',1/x>1 if n<=left else 1/x<1,True)
                if lo<=1<=hi:
                    uncertain.append(n)
                for total, form in zip(wins,('sparse','condensed')):
                    total.update(v['winners'][form])
            check(key+' crossing',data['brackets'],[[left,left+1]])
            if which=='available':
                check(key+' winners',wins,[{'piqp':255},{'quadprog':254,'daqp':1}])
                check(key+' intervals containing one',uncertain,[12,13,14])
            curves[key] = dict(bracket=data['brackets'][0],contains_one=uncertain,wins=wins,
                               sparse_over_condensed_median_lower_upper=ratios)
    choices = {}
    for k, cutoff in zip(SOLVERS,[7,23,24,7,24,7,7,None,7,None,8]):
        curve = c['rosters']['complete_within_'+k]['curve']
        actual = ''.join('-' if curve[str(n)] is None else 'S' if curve[str(n)]['median']>1 else 'C'
                         for n in range(8,25))
        expected = ''.join('-' if cutoff is None or (k=='ecos' and n==9) else 'C' if n<=cutoff else 'S'
                           for n in range(8,25))
        choices[k] = check('G1 preferred form N8-24 '+k,actual,expected)
    p = public['rows']
    best = p['fastest-screened']
    check('G1 reference KKT',f"{public['reference_kkt_max']:.2e}",'2.40e-13')
    check('G1 matched force maxima',[best['cells'],best['pairs'],round(best['largest'],5),round(best['first'],6)],
          [255,1785,.03958,.004242])
    check('G1 paired cells',[p.get(k,{}).get('cells',0) for k in SOLVERS],
          [255,255,255,252,255,0,255,0,0,0,9])
    for k,row in p.items():
        check(k+' paired attempts',row['pairs'],7*row['cells'])
        check(k+' maximum in worst cell',row['largest'],row['worst']['all_max'])
    check('G1 full-horizon differences',[round(p[k]['largest'],4) for k in ('clarabel','cvxopt','ecos','piqp')],
          [.1140,.5302,.0371,.0906])
    check('G1 HiGHS difference',f"{p['highs']['largest']:.1e}",'4.2e-06')
    check('G1 DAQP upper bound',p['daqp']['largest']<5.2e-10,True)
    check('G1 SCS difference',round(p['scs']['largest'],3),1.768)
    return dict(curves=curves,fixed=c['fixed'],complete_choices_N8_to_24=choices,paired_forces_N=p,
                reference_kkt_max=public['reference_kkt_max'])


def controls(d):
    w = d['warmstart_controlled']
    sweep = w['sweep']
    check('controlled design',[w['steps'],w['horizon'],w['reps'],[s['perturbation']['sigma'] for s in sweep]],
          [60,10,3,list(SIGMAS)])
    ranges = {}
    targets = {'DAQP':[.896,.931], 'PIQP':[.997,.999], 'ProxQP':[1.011,1.021], 'OSQP':[1.580,1.588]}
    for name, target in targets.items():
        rows = [s['results'][name] for s in sweep]
        ratios = [r['generic_cold_ms']/r['generic_warm_ms'] for r in rows]
        guesses = [r['generic_steps_with_guess'] for r in rows]
        check(name+' generic ratios',[round(min(ratios),3),round(max(ratios),3)],target)
        check(name+' explicit guesses',[min(guesses),max(guesses)],[57,58] if name=='ProxQP' else [59,59])
        ranges[name] = dict(cold_over_guess=ratios,guess_counts=guesses)
    a = sweep[2]['results']['DAQP']
    change = sweep[2]['perturbation']['median_rel_step']*100
    ratios = [a['cold_ms']/a['reset_ms'],a['reset_ms']/a['warm_ms']]
    check('DAQP at sigma=1e-4',[round(change,3),round(ratios[0],1),round(ratios[1],2)],[.597,24.8,1.22])
    ct = sweep[1]['osqp_check_termination']['1']
    osqp = ct['reset']['median_ms']/ct['warm']['median_ms']
    check('archived OSQP ratio',round(osqp,2),6.49)
    return dict(generic=ranges,daqp_fresh_reset_and_reset_warm=ratios,step_percent=change,osqp_reset_warm=osqp)


def osqp_validation(d):
    g = d['matched']
    check('G2 strict interior at seed 0, sigma=1e-4',g['cells']['s0_j2']['strict_interior'],58)
    for k in ('sparse','wbc'):
        table = g['table6'][k]
        check('G2 '+k+' reference coverage',[len(table),{(v['n'],v['n_reference']) for v in table.values()}],
              [22,{(75,15)}])
    comp = g['comparisons']
    check('G2 grid size',len(comp),80)
    steps = passed = 0
    details = {}
    for j,ct,eps in product(range(5),(1,5,10,25),('0.001','1e-05','1e-07','1e-09')):
        key = f'j{j}_ct{ct}_eps{eps}'
        row = comp[key]
        failures = []
        for arm in ('reset','warm'):
            r = row[arm]
            check(key+' '+arm+' codes',[r['attempted'],r['ok'],r['termination']],[900,900,{'solved':900}])
            outside = sum(sum(row['by_seed'][str(s)][arm]['outside']) for s in range(5))
            check(key+' '+arm+' misses',[r['outside'],r['eligible']],[outside,outside==0])
            failures.append(outside)
            steps += r['ok']
        reset, warm = (row[k]['ms']['cells'] for k in ('reset','warm'))
        cell = row['raw_reset_over_warm']
        check(key+' matched reset/warm',cell['cells'],[[a/b for a,b in zip(x,y,strict=True)]
                                                       for x,y in zip(reset,warm,strict=True)])
        x,lo,hi = paired(key,cell)
        valid = not any(failures)
        check(key+' screen',[row['eligible'],row['screened_ratio']],[valid,x if valid else None])
        passed += valid
        if j==1 and ct==1:
            details[eps] = dict(median=x,ci95=[lo,hi],outside_reset_warm=failures,eligible=valid)
    check('G2 solved calls and complete pairs',[steps,passed],[144000,40])
    loose = details['0.001']
    check('G2 loose',[round(loose['median'],3),*loose['outside_reset_warm']],[5.719,900,402])
    for eps, expected in [('1e-07',[2.173,1.840,2.232]),('1e-09',[1.731,1.470,1.755])]:
        r = details[eps]
        check('G2 qualified '+eps,[r['eligible'],*[round(x,3) for x in [r['median'],*r['ci95']]]],[True,*expected])
    return dict(solved=steps,qualified_comparisons=passed,comparisons=len(comp),sigma_2e_5_check_1=details,
                interior_seed_zero_sigma_1e_4=g['cells']['s0_j2']['strict_interior'])


def interfaces(d):
    g = d['interface']
    check('G3 library and cases',[g['backend'],len(g['shared_sha256']),len(g['cases'])],['osqp',64,5])
    ranges = {}
    for case, entry in g['cases'].items():
        check('G3 '+case+' paths',len(entry['paths']),6)
        for k,r in entry['paths'].items():
            check('G3 '+case+' '+k,[r['attempts'],r['quality_failures_including_warmup'],r['reportable']],[60,0,True])
    rounds = sum(v['paths']['cpp_fresh']['attempts'] for v in g['cases'].values())
    for k, expected in [('python_fresh_over_cpp_fresh',[1.008,1.067]),
                        ('python_persistent_over_cpp_persistent',[.9985,1.013]),
                        ('qpsolvers_dense_over_cpp_fresh',[1.113,1.260])]:
        rows = [v['comparisons'][k] for v in g['cases'].values()]
        check('G3 '+k+' paired rounds',[r['pairs'] for r in rows],[60]*5)
        values = [r['paired_ratio']['median'] for r in rows]
        ranges[k] = [min(values),max(values)]
        check('G3 '+k,[float(f'{v:.4g}') for v in ranges[k]],expected)
    return dict(shared_sha256=g['shared_sha256'],rounds=rounds,paired_ratio_ranges=ranges)


def presets(d):
    name = 'srbd_mpc_condensed_N40'
    original = d['cpp_results']
    check('native reported cells and successes',[len(original),{r['n_ok'] for r in original}],[30,{100}])
    cold = {r['solver']:r for r in original if r['instance']==name}
    valid, = [r['records'] for r in d['hotstart']['cases'] if r['name']==name and r['seed']==0]
    for k,ref in d['public_inputs']['hot'].items():
        r = valid[k]
        check('G4 seed zero '+k,[r['n'],r['n_ok'],r['median_ms'],r['over_30ms']],
              [ref['n'],100,ref['median'],ref['over30']])
    out = {}
    for key, rows, target in [('archive',cold,[4563.9,19.98,228.41]),('validation',valid,[4168.57,19.38,215.13])]:
        a,b = (rows[k]['median_ms'] for k in ('qpOASES','qpOASES_mpc'))
        check('G4 '+key,[round(a,1 if key=='archive' else 2),round(b,2),round(a/b,2)],target)
        out[key] = dict(default_ms=a,mpc_ms=b,default_over_mpc=a/b)
    return out


def structured(d):
    tables = d['structured']['tables']
    keys = ['N10','N20','N30','N40','WBC']
    expected = {'qpswift':[.454,1.089,1.731,2.379,.285],'piqp':[.616,1.470,2.209,3.220,.146],
                'hpipm_balance':[1.022,1.989,3.231,4.890,.263],'hpipm_speed_abs':[90,0,0,0,45],
                'hpipm_speed_abs_iter100':[.910,2.010,3.078,4.509,90]}
    summary = {}
    for solver, printed in expected.items():
        cells = summary[solver] = []
        for n,value in zip(keys,printed):
            r = tables[n][solver]
            ms = r['cold_ms']['median_block_median']
            complete = isinstance(value,float)  # Incomplete cells print the integer eligible count.
            check('G5 '+solver+' '+n,[r['n_attempted'],r['complete_blocks']==15,r['n_eligible'],ms is not None],
                  [225,complete,225 if complete else value,complete])
            check('G5 displayed '+solver+' '+n,round(ms,3) if ms is not None else r['n_eligible'],value)
            cells.append(dict(eligible=r['n_eligible'],cold_ms=ms))
    check('G5 HPIPM N40 status',tables['N40']['hpipm_speed_abs']['status'],{'1':225})
    ratio = paired('G5 PIQP/qpSWIFT',d['statistics']['structured_piqp_over_solver']['N40']['qpswift_cold_ms'])
    check('G5 paired median',ratio[0],tables['N40']['qpswift']['cold_ms']['piqp_over_solver'])
    check('G5 cold ratio and interval',[round(v,3) for v in ratio],[1.353,1.349,1.366])
    return dict(cases=keys,methods=summary,piqp_over_qpswift_N40=ratio)


def support(d):
    g = d['go2']
    def totals(block):
        return [sum(v[k] for v in block['solvers'].values()) for k in ('n_expected','n_quality_pass')]
    check('G6 cases',[g['n_unique'],len(g['reference']),len(g['per_case'])],[31]*3)
    by_contact = {k:totals(r) for k,r in g['by_support_after_switch'].items()}
    by_pose = {k:totals(r) for k,r in g['by_pose_after_switch'].items()}
    check('G6 support partitions',by_contact,{'2':[3960,2745],'3':[7920,5175],'4':[3960,2430]})
    check('G6 postures',sorted(by_pose),['crouched','loaded','nominal','tall'])
    total = check('G6 switch attempts and passes',totals(g['after_switch']),[15840,10350])
    check('G6 scheduled switches',g['switch_slots'],total[0])
    for partition in (by_pose,by_contact):
        check('G6 partition totals',list(map(sum,zip(*partition.values()))),total)
    return dict(unique=g['n_unique'],attempted_passed=total,by_contacts=by_contact,by_pose=by_pose)


def audit():
    docs, hashes = inputs()
    findings = {}
    for label, evaluate in [('archive',historical),('controls',controls),('G1',crossover),
                            ('G2',osqp_validation),('G3',interfaces),('G4',presets),
                            ('G5',structured),('G6',support)]:
        try:
            findings[label] = evaluate(docs)
        except (KeyError,TypeError,IndexError,ValueError,ZeroDivisionError) as error:
            raise ValueError(f'{label} evidence mismatch ({error})') from error
    return dict(schema=1,source_sha256=hashes,findings=findings)


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--out',type=Path,required=True)
    args = parser.parse_args(argv)
    text = json.dumps(audit(),indent=2,allow_nan=False,sort_keys=True)
    with args.out.open('x') as stream:
        stream.write(text+'\n')


if __name__=='__main__':
    main()
