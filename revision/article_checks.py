"""Check selected quantitative statements against audited summaries at publication precision.

This check concerns the authors' measurements. It never imputes a missing value,
fills a table or asks a fresh recording to reproduce an observed runtime.
"""
import argparse
import csv
from decimal import Decimal, ROUND_HALF_EVEN
import json
import math
from pathlib import Path
from .provenance import ROOT, read, need, sha, plan
from .replay import check_folder


class Record:
    def __init__(self,summary,data):
        self.summary = summary
        self.data = data
        self.rows = []
        self.seen = set()

    def source(self,name):
        if name.startswith('data/'):
            p=self.data/name[5:]
        elif name.startswith('revision/'):
            p=ROOT/name[9:]
        else:
            p=self.summary/name
        self.name=name
        self.digest=sha(p)
        return read(p)

    def check(self,section,label,value,printed,rule='rounded'):
        need((section,label) not in self.seen, 'duplicate check '+label)
        self.seen.add((section,label))
        if rule=='same':
            ok = value==printed
            value,printed = [json.dumps(v,sort_keys=True,allow_nan=False) for v in (value,printed)]
        else:
            need(type(value) in (float,int) and math.isfinite(value), 'invalid statistic '+label)
            actual,shown = Decimal(str(value)),Decimal(str(printed))
            if rule=='rounded':
                ok=actual.quantize(shown,rounding=ROUND_HALF_EVEN)==shown
            elif rule=='less':
                ok=actual<shown
            elif rule=='count':
                ok=type(value) is int and value==printed
            else:
                raise ValueError(rule)
        need(ok,f'{section}: {label}, measured {value}, expected {rule} {printed}')
        self.rows.append([section,label,self.name,value,rule,printed,self.digest])

    def save(self,path):
        with path.open('x',newline='',encoding='utf8') as f:
            w=csv.writer(f,lineterminator='\n')
            w.writerow(['topic','quantity','input','audited_value','test','article_value','input_sha256'])
            w.writerows(self.rows)


def compiled(record):
    r=record.source('rotations.json')
    def c(label,value,expected,rule='rounded'):
        record.check('MPC formulation',label,value,expected,rule)
    for col,target in [('measured',18630),('pass_count',18630),('prelude_pass',7452)]:
        c(col,sum(p[col] for p in r['counts']),target,'count')
    for mode,values,brackets in [
        ('prepared',['1.44','1.16','1.51'],[[[21,22]],[[20,21]],[[21,22]]]),
        ('rebuild',['0.74','0.67','0.74'],[[[13,14]]]*3),
        ('cached',None,[[[22,23]],[[21,22]],[[20,21],[21,22],[22,23]]])]:
        (row,)=[j for j in r['comparisons'] if (j['mode'],j['pool'],j['screen'])==(mode,'after','primary')]
        block=sorted(row['orders'],key=lambda j:j['run'])
        c(mode+' brackets by order',[j['crossings'] for j in block],brackets,'same')
        if values:
            nums=[order['ratios']['20'] for order in block]
            for title,x,v in zip(('primary','minimum','maximum'),(nums[0],min(nums),max(nums)),values,strict=True):
                c(mode+' at N=20, '+title,x,v)
    spread=r['across_order_spread'].values()
    c('largest run to run ratio',max(a['max_over_min'] for a in spread),'1.65')
    c('smallest median spread',min(a['median_max_over_min'] for a in spread),'1.085')
    c('largest median spread',max(a['median_max_over_min'] for a in spread),'1.094')
    n=record.source('native/summary.json')
    for mask,number,ms in [(0,1692,'7550'),(128,10,'62.9'),(1023,10,'39.7')]:
        (case,)=[j for j in n['key_options'] if j['n']==40 and j['mask']==mask]
        for key,v in [('nWSR_median',number),('api_ms',ms)]:
            record.check('qpOASES',f'N=40, mask {mask}, {key}',case[key],v)
    a=record.source('auxiliary/summary.json')
    record.check('qpOASES','comparisons with timed solutions',a['comparisons'],48,'count')
    record.check('qpOASES','auxiliary traces',len(a['rows']),16,'count')


def mechanism(record):
    d=record.source('prox/digest.json')
    for k in ('changed_first_decision','changed_iteration_count','changed_status'):
        record.check('ProxQP',k,d[k],0,'count')
    for backend in d['mpc']:
        def c(label,v,ref):
            record.check('ProxQP '+backend['version'],label,v,ref,'count')
        c('baseline first stops',backend['baseline_counts']['first_trigger'],8)
        f=backend['feasible']
        c('feasible cases',f['n'],128)
        c('feasible cases labelled infeasible',f['status']['primal_infeasible'],66)
        c('first triggers',f['first_trigger'],56)
        c('original passing',f['clean_screen_pass'],54)
        c('diagnostic passing',f['signed_screen_pass'],112)


def snapshots(record):
    # snapshot_claims has already checked the detailed rows and complete case grid.
    d=record.source('snapshot_claims.json')
    record.check('MPC objective','restored N=40 cost',d['accuracy']['restored_cost'],'0.801780727')
    record.check('MPC objective','maximum force discrepancy in N',d['accuracy']['force_gap_N'],'7e-9','less')
    for arm,ref in [('default',[6,3,3]),('tight',[10,8,9])]:
        record.check('Tolerance',arm+' full quality, plus KKT, plus force',
                     d['accuracy']['complete_KKT_force'][arm],ref,'same')
    for key,val in [('found',4400),('quality',3200),('on_time_quality',3080)]:
        record.check('Loaded WBC','unpaced '+key,d['stress']['loaded'][key],val,'count')
    record.check('Loaded WBC','paced square quality in time',d['polygon']['outer']['quality_in_time'],1767,'count')
    record.check('Loaded WBC','paced 16-gon all criteria in time',d['polygon']['inner']['all_in_time'],1410,'count')
    record.check('Mixed requests','default OSQP backups',d['mixed']['osqp_backups'],6400,'count')
    record.check('Mixed requests','timely OSQP decisions failing objective',d['mixed']['timely_misses'],110,'count')
    record.check('Mixed requests','timely OSQP decisions',d['mixed']['timely_misses']+
                 d['mixed']['timely_qualified'],425,'count')


def projection(record):
    d=record.source('gpu/summary.json')
    record.check('CUDA','all four paired builds',len(d['pairs']),4,'count')
    need(all(p['compared']==459000 and p['code_mismatches']==p['round_mismatches']==0
             for p in d['pairs']),'unmatched GPU paths')
    record.check('CUDA','all pairs maximum discrepancy',max(v['maximum_dx'] for v in d['pairs']),
                 '1.7e-13','less')
    for method,limits in [('cuda',(('0.60','0.70'),('3.31','3.47'))),
                          ('warp',(('1.41','1.55'),('9.30','9.60')))]:
        arms=d['ranges'][method]
        need(len(arms)==3 and all(max(s['cpu_over_gpu'])<1 for s in arms.values()),'single requests')
        for n,ref in zip(['8','64'],limits):
            obs=arms['nominal_0123_push']['batches'][n]
            for key,val,shown in zip(('min','max'),(min(obs),max(obs)),ref):
                record.check('CUDA',f'{method} B={n} loaded ratio {key}',val,shown)
    pair=d['pairs'][0]
    record.check('CUDA','answer pairs in initial comparison',pair['compared'],459000,'count')
    record.check('CUDA','initial maximum primal discrepancy',pair['maximum_dx'],'1.7e-13','less')
    for method,cpu,device in [('cuda','1.93','87.91'),('warp','6.05','37.21')]:
        (block,)=[row for row in d['runs'] if row['pair']==1 and row['method']==method]
        row=block['results']['nominal_0123_push']
        for arm,s in [('host',cpu),('resident',device)]:
            record.check('CUDA',f'loaded single {method} {arm} median us',row[arm]['median_us'],s)
        if method=='cuda':
            for arm,s in [('host','418.02'),('resident','126.27')]:
                record.check('CUDA',f'loaded block B=64 {arm} median us',row['batches']['64'][arm+'_us'],s)
        record.check('CUDA',f'{method} CPU faster at B=8 in first pair',
                     row['batches']['8']['host_us']<row['batches']['8']['resident_us'],method=='cuda','same')


def imposed(record):
    d=record.source('data/'+plan()['closed']+'/summary.json')
    for name,target in [('plans_checked',8697),('cases',73),('common_steps',56)]:
        record.check('Standing feedback',name,d[name],target,'count')
    record.check('Standing feedback','delayed exit',d['policies']['late']['exits'],[57],'same')
    for policy,radius,pos,angle in [('immediate','0.9420','4.42','0.300'),
                                    ('late','1.0895','4.96','1.477'),('predict','0.9420','6.63','0.637')]:
        record.check('Standing feedback',policy+' spectral radius',d['local']['radius'][policy],radius)
        for k,s in [('rms_position_mm',pos),('rms_attitude_deg',angle)]:
            record.check('Standing feedback',policy+' '+k,d['policies'][policy]['common'][k]['median'],s)
    for policy,lo,hi in [('isolated','4.72','5.03'),('burst','4.16','6.40'),('buffer','4.80','7.26')]:
        for k,s in [('minimum',lo),('maximum',hi)]:
            record.check('Standing feedback',policy+' position RMS '+k+' mm',
                         d['policies'][policy]['full']['rms_position_mm'][k],s)


def release_and_delivery(record):
    a=record.source('cadence/summary.json')
    record.check('Release spacing','all observations',a['observations'],160000,'count')
    record.check('Release spacing','paired cells',a['eligible_pairs'],8,'count')
    record.check('Release spacing','every arm passed',a['all_screens_pass'],True,'same')
    record.check('Release spacing','late calls',sum(row['counts']['total_over'] for row in a['arms'].values()),0,'count')
    for solver,tail in [('qpmad','5.02'),('eiquadprog','5.08')]:
        row=a['periodic_over_continuous'][solver]
        record.check('Release spacing',solver+' periodic / continuous medians',row['median']['median'],'4.45')
        record.check('Release spacing',solver+' periodic / continuous p99',row['p99']['median'],tail)
    m=record.source('inner-feedback/summary.json')
    for span,over in [('outer',16),('inner',0)]:
        record.check('Standing friction',span+' violating ticks',m[span]['outside_ticks'],over,'count')
        record.check('Standing friction',span+' ticks',m[span]['ticks'],8697,'count')
        record.check('Standing friction',span+' exit',m[span]['exits'],[57],'same')
    for k,ref in [('burst','6.43'),('buffer','7.27')]:
        record.check('Standing friction',k+' largest position RMS in mm',
                     m['policies'][k]['full']['inner']['position_mm']['maximum'],ref)
    p=record.source('online/summary.json')
    for k,ref in [('requests',909),('policy_exposures',1368),('shared_requests',459),('common_steps',31)]:
        record.check('Simulated delivery',k,p[k],ref,'count')
    for arm,n,valid,late in [('piqp',360,360,0),('osqp',96,0,93),('osqp_tight',453,453,453)]:
        row=p['unique_by_arm'][arm]
        for key,ref in [('n',n),('screened',valid),('late',late)]:
            record.check('Simulated delivery',arm+' '+key,row[key],ref,'count')


def actuation(record):
    curves=record.source('actuation.json')['horizons']
    for n,plant,target in [('10','euler','25.26'),('10','zoh','23.33'),
                            ('40','euler','24.97'),('40','zoh','22.97')]:
        arm=curves[n]['plants'][plant]
        label='N='+n+' '+plant
        need(len(arm['brackets'])==1 and not arm['sign_disagreements'],label)
        crossing=arm['brackets'][0]
        need(crossing['direction']=='up' and crossing['left']['rho']<1<crossing['right']['rho'],
             label+' direction')
        midpoint=(crossing['left']['delay_ms']+crossing['right']['delay_ms'])/2
        record.check('Constant delay',label+' crossing midpoint (ms)',midpoint,target)


def common_paths(record):
    d=record.source('roster/summary.json')
    def check(label,value,target,rule='count'):
        record.check('Common interface',label,value,target,rule)
    for k,num in [('attempts',7695),('valid',7125),('quality',5510),('restored',4945),
                  ('first',4220),('unsupported',285)]:
        check(k,d['measured'][k],num)
    check('warmups',d['warmup']['attempts'],3078)
    check('largest reference residual',d['max_kkt'],'2.1e-12','less')
    check('qpSWIFT first command eligible cells',d['paths']['sparse/qpswift']['complete']['first'],56)
    paths=d['curves']
    switch=[[18,19],[19,20],[20,21]]
    for screen,pool,want in [('quality','wrappers',[[11,12]]),('quality','plus_pair',[[24,30]]),
                             ('quality','original14',[[24,30]]),('quality','without_pair',[[10,11]]),
                             ('quality','all16',switch),('quality','fixed16',switch),
                             ('first','all16',switch),('first','fixed16',[[24,30]]),
                             ('restored','all16',switch)]:
        event=paths[screen][pool]
        need(not event['tied'] and not event['incomplete'],'missing comparison or tie')
        check(screen+' '+pool+' changes',event['crossings'],want,'same')
    key=paths['quality']['all16']
    check('winners',key['winner_counts'],dict(condensed=dict(eiquadprog=35,qpmad=22),
          sparse=dict(qpswift=56,piqp=1)),'same')
    check('seed spans straddle one',key['straddles'],[17,19,20,23],'same')
    check('fixed, first force',paths['first']['fixed16']['winner_counts']['sparse'],{'piqp':57},'same')
    for n,target in enumerate(['1.19','0.83','1.06','0.94'],18):
        check('paired median at '+str(n),next(v['median'] for v in key['curve'] if v['N']==n),
              target,'rounded')


    import gzip
    source=record.summary/'roster/attempts.json.gz'
    with gzip.open(source,'rt') as f:
        excluded=[v for v in json.load(f) if v['solver']=='qpswift' and not v['first']]
    record.name='roster/attempts.json.gz'
    record.digest=sha(source)
    check("excluded command input",sorted(set((v['N'],v['seed']) for v in excluded)),[(40,0)],'same')
    check("excluded first command error (N)",max(v['first_N'] for v in excluded),'0.0149','rounded')


def stateful(record):
    d=record.source('persistent/summary.json')
    record.check('Retained state','service calls',d['requests'],288,'count')
    for method,late,median in [('fresh',96,'100.07'),('reset',96,'67.32'),('retained',60,'52.18')]:
        r=d['policies'][method]
        need(r['observed']['n']==96 and r['updates']['n']==93,'incorrect call counts')
        for k,num in [('screened',96),('late',late)]:
            record.check('Retained state',method+' '+k,r['observed'][k],num,'count')
        record.check('Retained state',method+' updates ms',r['updates']['median_ms'],median)
        record.check('Retained state',method+' exits',r['exits'],[32]*3,'same')
    with (record.summary/'persistent/exposures.csv').open() as f:
        ready=sorted((int(v['run']),int(v['t'])) for v in csv.DictReader(f) if v['late']=='False')
    need(ready==[(r,t) for r in range(3) for t in range(1,13)],'release distribution')


def switches(record):
    d=record.source("dynamic/summary.json")
    def check(label,val,goal,rule="count"):
        record.check("Changes of contact",label,val,goal,rule)
    check("all paths",d['totals'],dict(attempts=51840,successful=50684,passing=50682,
                                      priming=864,priming_failed=30),"same")
    surface={v['scenario']:v for v in d['coverage'] if v['N']==40}
    for task,changes in [('baseline',10),('stress',177),('trot',24)]:
        check(task+" updates",surface[task]['updates'],177)
        check(task+" changed sets",surface[task]['changes'],changes)
    check("binding friction and normal bounds",surface['stress']['both'],180)
    for key,expected in [('med_active','162.5'),('med_changes','27'),('med_shifted_changes','14')]:
        check("force limit "+key,surface['stress'][key],expected,'rounded')
    event,=[v for v in d['windows'] if (v['N'],v['scenario'],v['window'])==(40,'trot','at')]
    check("support switches",event['support_switches'],27)
    check("overlap",event['tight_changes'],3)
    keys='scenario form api window numerator denominator N'.split()
    ratios={tuple(v[k] for k in keys): v for v in d['ratios']}
    def ratio(prefix,values):
        for horizon,expected in zip((10,20,30,40)[-len(values):],values):
            row=ratios[(*prefix.split(),horizon)]
            check(prefix+' '+str(horizon),row['qualified_ratio'],expected,
                  'same' if expected is None else 'rounded')
        return row
    for window,reset,warm in [('jump',25,21),('between',81,0),('updates',106,21)]:
        pair=ratios['stress','condensed','daqp',window,'reset','warm',40]
        check('DAQP force limits late '+window,[pair['num_above30_ms'],pair['den_above30_ms']],
              [reset,warm],'same')
    ratio('baseline condensed daqp updates reset warm',['0.90'])
    for w,dc,pc in [('updates','7.26','3.13'),('jump','1.08','0.54'),('between','7.71','3.13')]:
        ratio('stress condensed daqp '+w+' reset warm',[dc])
        if w!='updates':
            ratio('stress condensed proxqp '+w+' reset warm',[pc])
    ratio('baseline condensed proxqp updates reset warm',['1.69','2.10','2.18','2.90'])
    ratio('baseline sparse proxqp updates reset warm',['1.10','1.10','1.10','1.07'])
    ratio('stress condensed proxqp updates reset warm',['5.82','2.82','3.19','3.13'])
    ratio('stress sparse proxqp updates reset warm',[None]*4)
    for form,val,late in [('condensed','1.71',11),('sparse','2.49',27)]:
        row=ratio('trot '+form+' daqp at reset warm',[val])
        check(form+' DAQP reset late at switch',row['num_above30_ms'],27)
        check(form+' DAQP warm late at switch',row['den_above30_ms'],late)
        ratio('trot '+form+' proxqp updates reset warm',[None]*4)
    ratio('trot condensed daqp at restart warm',['3.79'])
    for name,value in [('osqp_generic at cold guess','1.07'),('osqp at reset warm','1.05'),
                       ('osqp at restart warm','1.47')]:
        row=ratio('trot condensed '+name,[value])
        check(name+' both late',[row['num_above30_ms'],row['den_above30_ms']],[27,27],'same')
    for task,form,method,miss in [('trot','condensed','proxqp',17),('trot','sparse','proxqp',10),
                                  ('stress','sparse','proxqp',10),('trot','sparse','osqp',1)]:
        path,=[v for v in d['paths'] if (v['scenario'],v['form'],v['api'],v['leg'],v['N'])==
               (task,form,method,'warm',40)]
        check(' '.join([task,form,method,'failures']),path['n']-path['success'],miss)
    r=record.source("recovery/summary.json")
    totals=r['totals']['updates']
    for k,target in [('groups',5664),('retries',167),('retry_quality',167),('quality',5664),('late',3090)]:
        check('recovery '+k,totals[k],target)
    check('initial decisions',totals['first_status'],dict(PROXQP_SOLVED=5497,
          PROXQP_MAX_ITER_REACHED=74,PROXQP_PRIMAL_INFEASIBLE=93),'same')
    for form,n,t,u in [('condensed',17,'0.58','0.57'),('sparse',12,'0.21','0.23')]:
        rows={v['window']:v for v in r['ratios'] if (v['N'],v['scenario'],v['form'])==(40,'trot',form)}
        for leg,expected in [('reset',0),('warm',n)]:
            check(form+' '+leg+' retries',rows['updates'][leg]['retries'],expected)
        for w,target in [('updates',t),('at',u)]:
            check(form+' recovery '+w,rows[w]['qualified_ratio'],target,'rounded')


def paced_sequences(record):
    d=record.source('native/summary.json')
    rows={(v['n'],v['method']):v for v in d['deadlines']}
    need(len(rows)==len(d['deadlines'])==6,'unexpected path count')
    for n,k,p99,peak,late in [
            (0,'qpmad','0.114','0.225',0),(0,'eiquadprog','0.109','0.240',0),
            (40,'PIQP_sparse','11.024','13.720',0),(40,'qpSWIFT_sparse','9.416','11.041',0),
            (40,'eiquadprog','13.956','15.333',0),(40,'qpOASES_hot','34.255','47.110',481)]:
        r=rows[n,k]
        prefix=f'N={n} {k} '
        for name,value in [('attempted',10000),('passed',10000),('over',late)]:
            record.check('Paced service',prefix+name,r[name],value,'count')
        for name,value in [('p99',p99),('max',peak)]:
            record.check('Paced service',prefix+name+' ms',r['total_ms_'+name],value)
    record.check('Paced service','hot median ms',rows[40,'qpOASES_hot']['total_ms_median'],'23.116')


def main():
    ap=argparse.ArgumentParser(description=__doc__)
    for key in ('summary','data','out'):
        ap.add_argument('--'+key,type=Path,required=True)
    args=ap.parse_args()
    check_folder(args.summary)
    record=Record(args.summary,args.data)
    for group in (compiled,mechanism,snapshots,projection,imposed,release_and_delivery,common_paths,stateful,switches,paced_sequences,actuation):
        group(record)
    record.save(args.out)
    print('Checked',len(record.rows),'article statistics')

if __name__=='__main__':
    main()
