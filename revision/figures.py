"""Data-only, vector PDF figures for the revision. Run from the repository root."""
import argparse
import csv
import json
from pathlib import Path
import matplotlib
matplotlib.use('Agg')
from matplotlib import pyplot as plt
from matplotlib import ticker
import numpy as np
from .tables import read,VAL,HERE
from .check_guard import verify as guard

plt.rcParams.update({'font.size':8,'axes.spines.top':False,'axes.spines.right':False,
    'axes.edgecolor':'#64717a','axes.linewidth':.6,'axes.labelcolor':'#1b3041',
    'axes.titlesize':9,'axes.titleweight':'bold','axes.titlepad':8,
    'xtick.color':'#334d5b','ytick.color':'#334d5b','ytick.labelsize':7,'xtick.labelsize':7,
    'xtick.major.width':.6,'ytick.major.width':.6,'lines.markeredgewidth':.8,
    'legend.fontsize':7.3,'legend.frameon':False,'mathtext.fontset':'dejavusans',
    'pdf.fonttype':42,'font.family':'DejaVu Sans','axes.unicode_minus':True})
COL=('#105687','#c35d13','#00816e','#7d4980','#52575d','#a13449')
STYLES=('-','--','-.',':','-','--')
MARK=('o','s','^','D','X','v')

def save(fig,dest,name):
    with (dest/(name+'.pdf')).open('xb') as f:
        fig.savefig(f,format='pdf',bbox_inches='tight',pad_inches=.04,
                    metadata={'Creator':'revision.figures','CreationDate':None,'ModDate':None})
    plt.close(fig)

def frame(ax):
    ax.grid(axis='y',color='#d8e0e3',lw=.55)
    ax.set_axisbelow(True)
    ax.tick_params(length=3)

def trace(ax,x,y,lo,hi,name,i):
    ax.fill_between(x,lo,hi,alpha=.10,facecolor=COL[i],edgecolor='none')
    ax.plot(x,y,STYLES[i],color=COL[i],marker=MARK[i],markersize=3.2,lw=1.3,
            label=name,markerfacecolor='white' if i!=0 else COL[i])

def form(dest,summary):
    fig,axes=plt.subplots(2,1,figsize=(5.15,4.20),gridspec_kw={'hspace':.72})
    v=read(VAL/'crossover.json')['rosters']
    a=axes[0]
    for k,(name,label) in enumerate([('available','Available'),('fixed','Common roster'),
                                    ('build_proxy','Generation proxy')]):
        c=v['complete_'+name]['curve']
        x=np.arange(8,25)
        l,m,h=np.array([(1/c[str(n)]['ci95'][1],1/c[str(n)]['median'],1/c[str(n)]['ci95'][0])
                        for n in x]).T
        trace(a,x,m,l,h,label,k)
    a.set_xticks(np.arange(8,25,2))
    a.set_xlim(7.75,24.25)
    a.set_title('A    Validation  /  Python wrappers',loc='left')
    rows=list(csv.DictReader((summary/'crossover.csv').open()))
    b=axes[1]
    b.set_title('B    Revision  /  common C++ harness',loc='left')
    for k,(name,label) in enumerate([('prepared','Prepared'),('cached','Cached'),('rebuild','Rebuilt')]):
        items=[r for r in rows if r['mode']==name and r['pool']=='after' and
               r['alternate_yaw']=='False' and r['screen']=='primary']
        items.sort(key=lambda v:int(v['n']))
        assert len(items)==19 and all(int(r['paired'])==3 for r in items)
        x,m,l,h=np.array([[float(r[key]) for key in ['n','sparse_over_condensed','minimum','maximum']]
                          for r in items]).T
        trace(b,x,m,l,h,label,k)
    b.set_xticks([8,10,12,14,16,18,20,22,24,30,40])
    b.set_xlim(7.45,40.55)
    b.set_xlabel('Prediction horizon, $N$')
    for a in axes:
        frame(a)
        a.axhline(1,ls=':',lw=.95,color='#414548')
        a.set_yscale('log',base=2)
        a.set_yticks([.25,.5,1,2,4],['0.25','0.5','1','2','4'])
        a.yaxis.set_minor_locator(ticker.NullLocator())
        limits=a.get_ylim()
        a.set_ylim(min(.23,limits[0]),max(4.55,limits[1]))
        a.set_ylabel('Sparse / condensed')
        a.legend(loc='upper center',bbox_to_anchor=(.5,-.27 if a is axes[1] else -.16),
                 ncol=3,columnspacing=1.7,handlelength=2.4)
    save(fig,dest,'formulation')

def osqp(dest):
    data=read(VAL/'matched.json')['comparisons']
    fig,ax=plt.subplots(figsize=(5.15,2.62))
    frame(ax)
    for k,interval in enumerate([1,5,10,25]):
        for j,tol in enumerate([.001,1.e-5,1.e-7,1.e-9]):
            d=data[f'j1_ct{interval}_eps{tol}']
            t=d['raw_reset_over_warm']
            mid=t['median']
            lo,hi=t['ci95']
            x=j+.145*(k-1.5)
            ax.vlines(x,lo,hi,color=COL[k],lw=.9)
            ax.plot(x,mid,marker=MARK[k],color=COL[k],markersize=5,
                    markerfacecolor=COL[k] if d['eligible'] else 'white',linestyle='none',
                    label=str(interval) if j==0 else None)
    ax.legend(loc='upper right',ncol=2,columnspacing=1.2,handlelength=1.2,title='Iterations between checks',title_fontsize=7.2)
    ax.axhline(1,ls=':',lw=.9,color='#4f5962')
    ax.set_xticks(range(4),[r'$10^{-3}$',r'$10^{-5}$',r'$10^{-7}$',r'$10^{-9}$'])
    ax.set(xlabel='Requested absolute and relative tolerances',ylabel='Reset / warm',ylim=(.3,9.25),xlim=(-.49,3.49))
    ax.set_yticks(range(1,10))
    save(fig,dest,'osqp')

def feedback(dest,root):
    d=root/'closed-loop-01'
    s=read(d/'summary.json')
    assert s['plans_checked']==8697 and s['common_steps']==56
    fig,(a,b)=plt.subplots(2,1,figsize=(5.15,3.85),gridspec_kw={'hspace':.72})
    with np.load(d/'replays.npz',allow_pickle=False) as z:
        for i,(key,label) in enumerate([('immediate','Immediate'),('late','Delayed'),('predict','Predicted')]):
            x=z[key+'_00_state']
            a.plot(np.arange(len(x))*.03,np.abs(x[:,:3]).max(axis=1),STYLES[i],color=COL[i],lw=1.25,label=label)
        for p in s['disturbances']:
            t=p['start_step_zero_based']*.03
            a.axvspan(t,t+.12,color='#6e8590',alpha=.18,lw=0)
    frame(a)
    a.set_title('A    Attitude response under imposed delays',loc='left')
    a.set(ylabel='Max. angle (rad)',xlabel='Time (s)',xlim=(0,3.6))
    a.axhline(.1,color='#4a545b',lw=.8,ls=':')
    a.legend(loc='upper right',handlelength=2.1,borderpad=.1,ncol=1,
        bbox_to_anchor=(1.01,.85),labelspacing=.2)
    a.set_xticks(np.arange(0,3.61,.6))
    rows=list(csv.DictReader((d/'episodes.csv').open()))
    b.set_title('B    Tracking under 12 missed updates in 120 steps',loc='left')
    for i,(policy,name) in enumerate([('isolated','Isolated, hold'),('burst','Burst, hold'),('buffer','Burst, advance')]):
        vals=np.array([float(x['rms_position_mm']) for x in rows if x['policy']==policy])
        assert len(vals)==[10,30,30][i]
        y=2-i
        b.scatter(vals,y+.13*np.sin(np.arange(len(vals))*2.4),s=11,edgecolors=COL[i],facecolors='none',lw=.7)
        b.plot(np.median(vals),y,marker='D',markersize=4.4,color=COL[i])
    b.axvline(s['policies']['immediate']['full']['rms_position_mm']['median'],ls=':',lw=.9,color='#4f5962')
    b.set_yticks([2,1,0],['Isolated, hold','Burst, hold','Burst, advance'])
    b.set(ylim=(-.5,2.5),xlim=(4.,7.4),xlabel='Root-mean-square position error (mm)')
    b.grid(axis='x',lw=.55,color='#d8e0e3')
    b.set_axisbelow(True)
    save(fig,dest,'feedback')

def roster(dest,summary):
    """Show the finite sweep. Distant horizons are observations, without interpolants."""
    d=read(summary/'roster/summary.json')
    assert d['complete'] and d['timed']
    curves=d['curves']['quality']
    fig,axes=plt.subplots(2,1,figsize=(5.15,3.98),gridspec_kw={'hspace':.54})
    for ax,key,added,title in [
        (axes[0],'wrappers','plus_pair','A    Eleven packaged solvers'),
        (axes[1],'without_pair','all16','B    Fourteen solvers including HPIPM and qpSWIFT')]:
        for i,(choice,label) in enumerate(((key,'Without the pair'),(added,'With qpmad and eiquadprog'))):
            rows=curves[choice]['curve']
            assert [r['N'] for r in rows]==[*range(8,25),30,40]
            x,y,lo,hi=np.array([(r['N'],r['median'],*r['span']) if r['paired']==3 else
                                (r['N'],np.nan,np.nan,np.nan) for r in rows]).T
            ax.vlines(x,lo,hi,color=COL[i],lw=.8,alpha=.75,zorder=2)
            ax.plot(x[:17],y[:17],ls=STYLES[i],lw=1,color=COL[i],zorder=3)
            ax.plot(x,y,ls='none',marker=MARK[i],markersize=3.8,mec=COL[i],
                    mfc=COL[i] if i==0 else 'white',label=label,zorder=4)
        frame(ax)
        ax.axhline(1,ls=':',lw=1.1,color='#414548')
        ax.set_xticks([8,10,12,14,16,18,20,22,24,30,40])
        ax.set_xlim(7.4,40.65)
        ax.set_yscale('log',base=2)
        ax.set_yticks([.25,.5,1,2,4],['0.25','0.5','1','2','4'])
        ax.yaxis.set_minor_locator(ticker.NullLocator())
        lo,hi=ax.get_ylim()
        ax.set_ylim(min(.19,lo),max(4.20,hi))
        ax.set_ylabel('Sparse / condensed')
        ax.set_title(title,loc='left')
    axes[1].set_xlabel('Prediction horizon, $N$')
    axes[1].legend(loc='upper center',bbox_to_anchor=(.5,-.31),ncol=2,
                   handletextpad=.4,columnspacing=2)
    save(fig,dest,'roster')

def build(dest,summary,root):
    if not __debug__:
        raise RuntimeError('assertions required')
    dest.mkdir(exist_ok=False)
    form(dest,summary/'native')
    roster(dest,summary)
    osqp(dest)
    feedback(dest,root)

if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--summary',type=Path,required=True)
    p.add_argument('--data',type=Path,required=True)
    p.add_argument('--out',type=Path,required=True)
    a=p.parse_args()
    build(a.out,a.summary,a.data)
