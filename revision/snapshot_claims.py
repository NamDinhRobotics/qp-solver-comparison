"""Check the manuscript's numerical claims against seven independently replayed summaries."""
import argparse
from decimal import Decimal
from itertools import product
import json
import math
from pathlib import Path

FILES = ('accuracy','agreement','stress','mixed','supervisor','contact','polygon')
SOLVERS = 'clarabel cvxopt daqp ecos highs osqp piqp proxqp qpalm quadprog scs'.split()
PUSH = [f'{pose}_{feet}_push' for pose,feet in product(('nominal','tall'),('0123','012'))]
FAULT = 'impossible_request'


def require(ok, label):
    if not ok:
        raise ValueError(f'Claim mismatch in {label}')


def check(label, actual, expected):
    if actual != expected:
        raise ValueError(f'{label} expected {expected!r}, got {actual!r}')
    return actual


def printed(label, value, text):
    """Compare at the decimal place printed, including trailing zeroes."""
    target = Decimal(text)
    require(isinstance(value,(int,float)) and math.isfinite(value), label)
    check(label, Decimal(str(value)).quantize(target), target)
    return value


def index(label, rows, **axes):
    cells = {tuple(r[k] for k in axes): r for r in rows}
    require(len(rows)==len(cells) and set(cells)==set(product(*axes.values())), label+' grid')
    require(all(r['n']==100 for r in rows), label+' cell size')
    return cells


def totals(label, rows, **targets):
    return {k:check(label+' '+k, sum(r[k] for r in rows), n) for k,n in targets.items()}


def accuracy(a, g):
    check('accuracy calls', (a['attempts'],a['warmups']), (4400,132))
    grid = index('accuracy',a['rows'],case=['sparse40','synthetic'],mode=['default','tight'],solver=SOLVERS)
    ref = a['reference']['sparse40']
    peaks = {k:max(r['kkt'].values()) for k,r in a['reference'].items()}
    printed('sparse KKT',peaks['sparse40'],'2.39e-15')
    # Re-evaluating a stored witness changes the last few bits of a dot product.
    # Synthetic peak is 1.70974e-14 on Linux and 1.69864e-14 on Apple BLAS.
    require(abs(peaks['synthetic']-1.71e-14) <= math.ulp(1.), 'synthetic KKT')
    printed('sparse optimum',ref['f'],'-108.340951')
    printed('sparse constant',g['sparse_constant'],'109.142731')
    printed('condensed constant',g['condensed_constant'],'10862.903583')
    require(abs(ref['constant']-g['sparse_constant'])<1e-10, 'sparse constant agreement')
    check('lifted inputs',[r['version'] for r in g['comparisons']],['082','084'])
    for cost in [ref['f']+ref['constant'],g['sparse_J']] + [
            r[k] for r in g['comparisons'] for k in ('condensed_J','lifted_J')]:
        printed('restored cost',cost,'0.801780727')
    gaps = [r['force_difference_N'] for r in g['comparisons']]
    require(all(0<=x<7e-9 for x in gaps),'force agreement')

    def cell(solver,mode='tight'):
        return grid['sparse40',mode,solver]
    counts = {}
    for mode,expected in [('default',[6,3,3]),('tight',[10,8,9])]:
        q = cell('quadprog',mode)
        check('unsupported '+mode,(q['exceptions'],q['found']),({'ProblemError':100},0))
        good = [s for s in SOLVERS if cell(s,mode)['quality']==100]
        subsets = dict(complete=good,with_kkt=[s for s in good if cell(s,mode)['kkt_pass']==100],
                       with_force=[s for s in good if cell(s,mode)['action_pass']==100])
        check(mode+' eligible sets',subsets,g['checks'][mode])
        counts[mode] = check(mode+' complete, KKT, force',[len(x) for x in subsets.values()],expected)
    cv = cell('cvxopt','default')
    check('CVXOPT objective counts',(cv['distance_pass'],cv['shifted_pass']),(100,0))
    for k,text in zip(('distance_max','shifted_max','action_max'),('1.34e-7','1.45e-5','0.359')):
        printed('CVXOPT '+k,cv[k],text)
    for solver,text in [('osqp','1.84e-9'),('proxqp','2.47e-9'),('qpalm','1.92e-9')]:
        check(solver+' strict primal passes',cell(solver)['primal_pass'],0)
        printed(solver+' primal',cell(solver)['primal_max'],text)
    for solver,text in [('ecos','2.84e-6'),('highs','6.82e-6')]:
        r = cell(solver)
        check(solver+' tight tests',(r['primal_pass'],r['kkt_pass'],r['complete_duals']),(100,0,100))
        printed(solver+' stationarity',r['stationarity_max'],text)
    for solver,text in [('ecos','1.01e-11'),('proxqp','6.17e-9')]:
        printed(solver+' objective',cell(solver)['distance_max'],text)
    for solver,text in [('ecos','0.00379'),('proxqp','0.0000856'),('highs','0.0784')]:
        printed(solver+' command',cell(solver)['action_max'],text)
    osqp = {}
    for mode,error,ms,passes in [('default','5.87','25.0',0),('tight','0.000614','58.7',100)]:
        r = cell('osqp',mode)
        check('OSQP quality '+mode,(r['budget_ms'],r['quality'],r['on_time_quality']),(30,passes,0))
        osqp[mode] = dict(force_N=printed(mode+' command',r['action_max'],error),
                          median_ms=printed(mode+' median',r['time_ms']['median'],ms))
    return dict(max_kkt=peaks, restored_cost=g['sparse_J'], force_gap_N=max(gaps),
                complete_KKT_force=counts, osqp=osqp)


def stress(s):
    check('stress calls',(s['attempts'],s['warmups']),(12100,363))
    cases = PUSH + [k.replace('push','rest') for k in PUSH] + [FAULT,'contradiction','reduced_support']
    index('stress',s['rows'],case=cases,mode=['default'],solver=SOLVERS)
    ref = s['reference']
    require(all(max(r['kkt'].values())<=1e-8 for r in ref.values() if 'kkt' in r),'stress KKT')
    for k in PUSH:
        r = ref[k]
        require(len(r['friction'])==3 and len(r['torque'])==1 and r['min_multiplier']>1e-8,k)
    nominal = ref[PUSH[0]]
    for x,text in zip(nominal['position_accel'],('7.69','-2.94','2.99'),strict=True):
        printed('loaded acceleration',x,text)
    printed('normal sum',nominal['force_normal_sum'],'206.94')
    loaded = [r for r in s['rows'] if r['case'] in PUSH]
    push = totals('loaded',loaded,found=4400,quality=3200,on_time_quality=3080)
    for solver,late,error in [('ecos',41,'1.26'),('highs',79,'9.49e-6')]:
        rows = [r for r in loaded if r['solver']==solver]
        totals(solver,rows,quality=400,late=late,kkt_pass=0)
        printed(solver+' force error',max(r['force_max'] for r in rows),error)
    for solver in ('osqp','qpalm','scs'):
        totals(solver,[r for r in loaded if r['solver']==solver],found=400,quality=0)

    for case in (FAULT,'contradiction'):
        rows = [r for r in s['rows'] if r['case']==case]
        totals(case,rows,found=0,n=1100)
        require(all(not r['exceptions'] and r['finite_returned']<=r['vector_returned'] for r in rows),
                case+' unsuccessful statuses')
        for field,n in [('vector_returned',9),('finite_returned',8)]:
            require(all(r[field] in (0,100) for r in rows),case+' '+field)
            check(case+' wrappers '+field,sum(r[field]>0 for r in rows),n)
    recovery = totals('recovery',[r for r in s['rows'] if r['case']==FAULT],backup=1100,backup_on_time=900)
    printed('synthetic gap',ref['contradiction']['infeasible_gap'],'-50.00000')
    gap = printed('Go2 gap',ref[FAULT]['infeasible_gap'],'-67.81347')
    cap = printed('normal cap',ref['reduced_support']['force_normal_sum'],'90.00000')
    printed('weight',cap-gap,'157.81347')
    printed('vertical COM bound',9.81*(cap/(cap-gap)-1),'-4.22')
    printed('vertical base',ref['reduced_support']['position_accel'][2],'-4.60')
    return dict(loaded=push,recovery=recovery,required_normal_N=cap-gap)


def mixed(m, v):
    d = m['design']
    check('mixed design',(m['measured'],m['warmup'],d['count'],d['warmup'],d['fallback'],
                          d['target_ns'],d['threshold']), (40000,400,10000,100,'daqp',1000000,1e-7))
    check('mixed paths',set(m['rows']),{'daqp','quadprog','piqp','osqp'})
    for solver,rows in m['rows'].items():
        z,route = rows['all'],v['rows'][solver]
        check(solver+' requests',[rows[k]['n'] for k in ('rest','tight','fault')],[4800,4800,400])
        totals(solver+' fault recovery',[rows['fault']],backup=400,delivered=400)
        require(len(rows['blocks'])==100 and all(b['n']==100 for b in rows['blocks']),solver+' blocks')
        totals(solver,rows['blocks'],**{k:z[k] for k in
               ('n','backup','accepted_but_outside_screen','late','delivered','delivered_in_budget')})
        fields = ('n','backup','backup_gate','accepted_but_outside_screen','delivered','late','delivered_in_budget')
        check(solver+' gate',tuple(z[k] for k in fields),(10000,6400,6400,2400,7600,9575,315)
              if solver=='osqp' else (10000,400,400,0,10000,0,10000))
        for k in ('qualified','on_time'):
            target = (1200,6400) if k=='qualified' else (61,254)
            check(solver+' '+k,(route['primary_'+k],route['backup_'+k]),
                  target if solver=='osqp' else (9600,400))
    misses = v['distinct_misses']
    check('unique missed commands',len({r['digest'] for r in misses}),2)
    check('distinct misses',len(misses),2)
    errors = {'nominal_012_rest':'5.51','tall_012_rest':'5.24'}
    check('missed tasks',{r['task'] for r in misses},set(errors))
    for r in misses:
        check('miss route',(r['solver'],r['route'],r['count']),('osqp','primary',1200))
        require(r['V']<=1e-7 and r['D']>1e-6, 'feasible objective miss')
        printed(r['task'],r['max_force_error_N'],errors[r['task']])
    check('OSQP objective misses',v['rows']['osqp']['primary_objective_miss'],2400)
    timely = check('timely misses',sum(r['count']-r['late'] for r in misses),110)
    osqp = m['rows']['osqp']['all']
    check('timely deliveries',osqp['n']-osqp['late'],425)
    check('timely split',timely+osqp['delivered_in_budget'],425)
    return dict(osqp_backups=osqp['backup'],timely_misses=timely,timely_qualified=osqp['delivered_in_budget'])


def contact(c, s):
    check('contacts',set(c['cases']),set(PUSH))
    check('friction model',(c['mu'],c['polygon_sides']),(.6,[4,8,16,32,64]))
    expected = dict(outer_square=4,inner_4=1,inner_8=3,inner_16=3,inner_32=3,inner_64=3,circle=4)
    counts = dict.fromkeys(expected,0)
    excess = []
    for name,case in c['cases'].items():
        models = case['variants']
        check(name+' models',set(models),set(expected))
        outer = models['outer_square']
        check(name+' outer rows',(len(outer['friction_faces']),outer['torque_bounds']),(3,['RL_thigh']))
        check(name+' effort limits',case['limits_Nm'],[23.7,23.7,45.43]*4)
        printed('rear left thigh torque',outer['torque_Nm'][c['joints'].index('RL_thigh')],'23.7')
        normals = outer['normal_bounds']
        require(len(normals) in (1,2) and all(k=='lower' for _,k in normals),name+' normal bounds')
        require(abs(outer['normal_sum_N']-s['reference'][name]['force_normal_sum'])<1e-7,name+' load')
        for model,r in models.items():
            w = r['witness']
            require(max(w['residuals'].values())<=1e-8 and abs(w['gap'])<1e-7
                    and abs(w['f']-w['dual_lower'])<1e-7 and w['min_multiplier']>1e-8,name+' '+model)
            margin = min(.6*fz-math.hypot(fx,fy) for fx,fy,fz in r['forces_N'])
            require(abs(margin-r['min_cone_margin_N'])<1e-8,name+' cone margins')
            if model=='outer_square':
                excess.append(-margin)
            else:
                require(margin>=-1e-7,name+' '+model+' cone feasibility')
            active = bool(r['friction_faces'] and r['torque_bounds'])
            check(name+' '+model+' joint activity',r['simultaneous'],active)
            counts[model] += int(active)
    check('joint activation counts',counts,expected)
    check('reported joint activity',c['simultaneous_counts'],counts)
    printed('minimum outer excess',min(excess),'1.85')
    printed('maximum outer excess',max(excess),'5.92')
    inner = c['cases'][PUSH[0]]['variants']['inner_16']
    printed('16-gon torque slack',inner['min_effort_slack_Nm'],'0.130')
    return dict(simultaneous=counts,outer_excess_N=[min(excess),max(excess)])


def polygon(p):
    check('paired design',(p['attempts'],p['warmups'],p['sides'],p['cone_tolerance_N']),
          (8800,264,16,1e-6))
    index('paired',p['cells'],case=PUSH,solver=SOLVERS,form=['inner','outer'])
    summary = {}
    for form,claims in [('outer',dict(quality=3200,quality_in_time=1767,meets_cone=0)),
                        ('inner',dict(quality=3400,quality_and_cone=3300,all_in_time=1410))]:
        cells = [r for r in p['cells'] if r['form']==form]
        summary[form] = totals(form,cells,n=4400,success=4400,**claims)
        for key,n in summary[form].items():
            check(form+' aggregate '+key,p['by_mode'][form][key],n)
    screened, bound = screened_excess([r for r in p['cells'] if r['form']=='inner'])
    check('maximum screened excess',bound,p['by_mode']['inner']['upper_bound_for_screened_N'])
    require(bound<=1e-5,'16-gon relaxed threshold')
    misses = [r for r in screened if r['quality']!=r['quality_and_cone']]
    check('cone miss cells',len(misses),1)
    r = misses[0]
    check('repeated excess',(r['case'],r['solver'],r['distinct_vectors'],r['meets_cone']),
          ('tall_012_push','proxqp',1,0))
    printed('ProxQP cone excess',r['max_cone_excess_N'],'5.86e-6')
    check('worst screened result',bound,r['max_cone_excess_N'])
    return dict(**summary,screened_max_excess_N=bound,
                relaxed=dict(cone_tolerance_N=1e-5,quality_and_cone=summary['inner']['quality']))


def screened_excess(cells):
    """Cell maxima equal the screened maximum only with all-pass or all-fail cells."""
    require(all(r['quality'] in (0,r['n']) for r in cells),'16-gon pass groups')
    screened = [r for r in cells if r['quality']]
    require(screened and all(0<=r['max_cone_excess_N']<math.inf for r in screened),
            'valid 16-gon maximum')
    return screened, max(r['max_cone_excess_N'] for r in screened)


def verify(summary):
    a,g,s,m,v,c,p = (json.loads((summary/(name+'.json')).read_bytes()) for name in FILES)
    check('shared solver versions',a['solver_versions'],s['solver_versions'])
    check('mixed versions',m['design']['versions'],s['solver_versions'])
    for key,version in [('daqp','0.12.1'),('quadprog','0.1.14'),('highspy','1.16.1')]:
        check(key+' version',s['solver_versions'][key],version)
    check('common load design',s['design_hash'],c['source']['design.json'])
    for key,sha in c['source'].items():
        check('stream load input '+key,m['design']['stress'][key],sha)
    return dict(accuracy=accuracy(a,g),stress=stress(s),mixed=mixed(m,v),
                contact=contact(c,s),polygon=polygon(p))


if __name__=='__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--summary',type=Path,required=True)
    parser.add_argument('--out',type=Path,required=True)
    args = parser.parse_args()
    result = json.dumps(verify(args.summary),allow_nan=False,indent=2)
    with args.out.open('x') as out:
        out.write(result+'\n')
    print('Verified snapshot claims against seven replay summaries')
