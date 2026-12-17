"""Render prospective figures and full row-level tables from a verified summary."""
import argparse
from pathlib import Path
import csv
import json

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import matplotlib.ticker as ticks
import numpy as np

INK='#172F4A'
TEAL='#007471'
GOLD='#BC511B'
GRAY='#5A6A78'
GRID='#D9E2E7'
BLUE='#34629B'
SOLS={'daqp':'DAQP','quadprog':'quadprog','piqp':'PIQP','proxqp':'ProxQP',
      'qpalm':'QPALM','osqp':'OSQP','scs':'SCS','clarabel':'Clarabel',
      'highs':'HiGHS','ecos':'ECOS','cvxopt':'CVXOPT'}
NATIVE={'qpmad':'qpmad','eiquadprog':'eiquadprog','qpOASES':'qpOASES',
        'qpOASES_mpc':'qpOASES MPC','qpOASES_hotstart':'qpOASES hot',
        'qpOASES_mpc_hotstart':'qpOASES MPC hot'}
NS=[10,20,30,40]
plt.rcParams.update({'pdf.fonttype':42,'font.family':'DejaVu Sans','font.size':8.5,
                    'text.color':INK,'axes.labelcolor':INK,'axes.edgecolor':GRID,
                    'xtick.color':GRAY,'ytick.color':GRAY,'axes.titleweight':'bold',
                    'axes.titlesize':9,'axes.spines.top':False,'axes.spines.right':False,
                    'axes.spines.left':False, 'axes.axisbelow':True,
                    'axes.grid':True,'grid.color':GRID,'grid.linewidth':.55,
                    'xtick.major.size':0,'ytick.major.size':0,'legend.frameon':False})


def save(fig,out,name):
    fig.savefig(out/(name+'.pdf'),bbox_inches='tight',pad_inches=.06,
                metadata={'CreationDate':None,'ModDate':None})
    plt.close(fig)


def forms(z,out):
    ratios=z['ratios']
    fig,(a,b)=plt.subplots(1,2,figsize=(6.55,3.12),gridspec_kw={'width_ratios':[1,.91]})
    fig.subplots_adjust(wspace=.49)
    configs=[('available','Available',INK,'o'), ('fixed','Common',TEAL,'s'),
             ('fixed_screen','Common, screened',GOLD,'^')]
    for k,label,c,m in configs:
        a.plot(NS,[ratios[str(n)][k]['ratio'] or np.nan for n in NS],marker=m,
               color=c,label=label,lw=1.4,ms=5,mfc='white' if k=='fixed_screen' else c)
    a.axhline(1,ls='--',color=GRAY,lw=.9)
    a.set(yscale='log',xticks=NS,xlabel='Prediction horizon',ylabel='Condensed / sparse median')
    a.yaxis.set_major_locator(ticks.FixedLocator([.25,.5,1,2,4,8,16,32]))
    a.yaxis.set_major_formatter(ticks.FuncFormatter(lambda x,p:f'{x:g}'))
    a.minorticks_off()
    a.legend(loc='upper left',fontsize=7.6,handlelength=1.5,borderaxespad=.2)
    a.set_title('(a) Fastest eligible backends',loc='left',pad=8)
    a.margins(y=.23)
    names=[s for s in SOLS if all(s in ratios[str(n)]['within'] for n in NS)]
    vals=np.array([[ratios[str(n)]['within'][s] for n in NS] for s in names])
    b.grid(False)
    b.imshow(np.log2(vals),aspect='auto',cmap='BrBG',vmin=-4,vmax=4)
    b.set_xticks(range(4),NS)
    b.set_yticks(range(len(names)),[SOLS[s] for s in names],fontsize=7.5)
    for (i,j),v in np.ndenumerate(vals):
        b.text(j,i,f'{v:.2f}' if v<10 else f'{v:.1f}',ha='center',va='center',
               fontsize=7.1,color='white' if abs(np.log2(v))>2.35 else INK)
    b.set_title('(b) Same backend',loc='left',pad=8)
    b.set_xlabel('Prediction horizon')
    save(fig,out,'formulations')


def wbc(z,out):
    fig,axs=plt.subplots(1,2,figsize=(6.55,3.05),gridspec_kw={'width_ratios':[1.15,.85]})
    fig.subplots_adjust(wspace=.58)
    for ax,rows,names,title in [
        (axs[0],z['main']['wbc_id'],SOLS,'(a) Python entry point'),
        (axs[1],z['native']['wbc_id'],NATIVE,'(b) Native cold calls')]:
        keys=sorted([s for s in names if not s.endswith('_hotstart') and rows[s]['status']=='ok'],
                    key=lambda s: rows[s]['median_ms'])
        y=np.arange(len(keys))
        for i,k in enumerate(keys):
            r=rows[k]
            ax.plot([r['median_ms'],r['p99_ms']],[i,i],lw=1.5,color=GRAY)
        for k,label,c,marker in [('median_ms','Median',TEAL,'o'),('p99_ms','p99',GOLD,'D')]:
            ax.scatter([rows[s][k] for s in keys],y,c=c,s=20,marker=marker,label=label,zorder=4)
        ax.axvline(1,ls='--',lw=1,color=GRAY)
        ax.set(xscale='log',xlabel='Elapsed time (ms)')
        ax.set_xlim(min(.009, min(rows[s]['median_ms'] for s in keys)/1.3),
                    max(1.65,1.25*max(rows[s]['p99_ms'] for s in keys)))
        ax.set_yticks(y,[names[s] for s in keys],fontsize=7.7)
        ax.invert_yaxis()
        ax.xaxis.set_major_formatter(ticks.FuncFormatter(lambda v,p:f'{v:g}'))
        ax.minorticks_off()
        ax.set_title(title,loc='left',pad=7)
    axs[1].legend(loc='lower left',bbox_to_anchor=(.02,-.035),ncol=2,
                  fontsize=7.3,handletextpad=.2,columnspacing=.8)
    axs[1].set_ylim(len(keys)-.2,-.42)
    save(fig,out,'wbc')


def osqp(z,out):
    seq=z['warm']['sweep']
    xi=np.arange(len(seq))
    fig,axs=plt.subplots(1,2,figsize=(6.55,2.85))
    fig.subplots_adjust(wspace=.33)
    for ct,color in [('25',TEAL),('1',GOLD)]:
        for leg,marker in [('reset','s'),('warm','o')]:
            obs=[x['osqp'][ct]['legs'][leg] for x in seq]
            for ax,key,scale in zip(axs,('median_ms','first_control_error_inf_N_max'),(1000,1)):
                ys=[r[key]*scale if r[key] is not None else np.nan for r in obs]
                ax.plot(xi,ys,marker=marker,color=color,mec=color,
                        mfc='white' if leg=='reset' else color,lw=1.1,
                        linestyle='--' if leg=='reset' else '-',label=f'{ct}, {leg}',ms=4.5)
    for ax,heading,ylab in zip(axs,['(a) Time per update and solve','(b) Largest first-control error'],
                               ['Median (µs)','Maximum absolute error (N)']):
        ax.set_xticks(xi,[f"{x['step_percent']:.2g}" for x in seq])
        ax.set_xlabel('Median relative change in q (%)')
        ax.set_ylabel(ylab)
        ax.set_title(heading,loc='left',pad=8)
    axs[1].set_ylim(0,8)
    axs[1].tick_params(which='minor',length=0)
    axs[0].legend(ncol=2,bbox_to_anchor=(1.04,-.27),loc='upper center',
                  fontsize=7.6,columnspacing=2.7,handlelength=2.5)
    save(fig,out,'osqp')


def rows_csv(z,out):
    def flat(r):
        return {k:v for k,v in r.items() if not isinstance(v,(dict,list))}
    rows=[]
    for scope in ['main','native','matched','urdf']:
        for case,group in z[scope].items():
            for s,r in (group['rows'] if scope=='urdf' else group).items():
                modes=r if scope=='matched' else {'base':r}
                for mode,row in modes.items():
                    rows.append(dict(scope=scope,case=case,solver=s,mode=mode,**flat(row)))
                if scope=='native' and 'fresh' in r:
                    rows.append(dict(scope=scope,case=case,solver=s,mode='paired_reset',**flat(r['fresh'])))
    with (out/'static.csv').open('x',newline='') as file:
        w=csv.DictWriter(file,fieldnames=list(dict.fromkeys(k for r in rows for k in r)))
        w.writeheader()
        w.writerows(rows)
    rows=[]
    for step in z['warm']['sweep']:
        for scope in ('native','initvals','osqp'):
            for config,item in step[scope].items():
                for leg,v in item['legs'].items():
                    if v is not None:
                        rows.append(dict(sigma=step['sigma'],step_percent=step['step_percent'],
                                         scope=scope,configuration=config,leg=leg,**flat(v)))
    with (out/'sequences.csv').open('x',newline='') as file:
        w=csv.DictWriter(file,fieldnames=list(dict.fromkeys(k for r in rows for k in r)))
        w.writeheader()
        w.writerows(rows)


def main():
    ap=argparse.ArgumentParser(description=__doc__)
    ap.add_argument('summary',type=Path)
    ap.add_argument('outdir',type=Path)
    a=ap.parse_args()
    z=json.loads(a.summary.read_text())
    if z['protocol']['horizons']!=NS:
        ap.error('Require the full profile')
    a.outdir.mkdir(exist_ok=False,parents=True)
    for f in [forms,wbc,osqp,rows_csv]:
        f(z,a.outdir)


if __name__=='__main__':
    main()
