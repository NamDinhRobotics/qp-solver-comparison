"""Plot two paired comparisons from the indexed measurements."""
from pathlib import Path
from io import BytesIO
import argparse
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from .tables import read

def plot(src,out):
    d=read(src)
    navy,teal,amber='#183750','#00776d','#b94f2d'
    plt.rcParams.update({'font.size':10,'font.family':'DejaVu Sans',
        'axes.labelcolor':navy,'text.color':navy,'xtick.color':navy,'ytick.color':navy,
        'svg.fonttype':'none','svg.hashsalt':'qp-crossover-osqp'})
    fig,(a,b)=plt.subplots(1,2,figsize=(12.6,5.0),gridspec_kw={'width_ratios':[1.32,1]})
    fig.subplots_adjust(left=.067,right=.97,top=.79,bottom=.23,wspace=.24)
    for ax in (a,b):
        ax.set_axisbelow(True)
        ax.grid(axis='y',color='#d9e3e8',linewidth=.7)
        for name,sp in ax.spines.items():
            sp.set_visible(name=='bottom')
            sp.set_color('#b4c4ca')
        ax.tick_params(length=0,pad=6)
        ax.axhline(1,color='#586975',lw=1,ls='--')
    a.set_title('A   Formulation and solver choice',loc='left',fontweight='bold',pad=32)
    b.set_title('B   OSQP stopping tolerance',loc='left',fontweight='bold',pad=32)
    a.text(0,1.055,'Condensed / sparse time   ·   lower favors condensed',transform=a.transAxes)
    b.text(0,1.055,'Reset / warm time   ·   higher favors warm',transform=b.transAxes)
    ns=np.arange(8,25)
    a.set_yscale('log',base=2)
    for mode,title,color,marker in [('available','Best available',navy,'o'),
                                     ('fixed','Fixed roster',teal,'s'),
                                     ('build_proxy','With generator',amber,'^')]:
        curve=d['crossover']['rosters']['complete_'+mode]['curve']
        y=[curve[str(n)] for n in ns]
        lo,hi=np.asarray([r['ci95'] for r in y]).T
        a.fill_between(ns,lo,hi,color=color,alpha=.13,linewidth=0)
        a.plot(ns,[r['median'] for r in y],color=color,label=title,lw=1.9,marker=marker,ms=4)
    a.set_xticks(ns[::2])
    a.set_yticks([.25,.5,1,2,4],['0.25','0.5','1','2','4'])
    a.set_ylim(.210,6)
    a.set_xlim(7.7,24.35)
    a.set_xlabel('MPC horizon N',labelpad=6)
    a.legend(loc='upper left',bbox_to_anchor=(-.025,-.225),frameon=False,ncols=3,fontsize=9,columnspacing=1.2)
    for x,eps in enumerate((1e-3,1e-5,1e-7,1e-9)):
        rec=d['matched']['comparisons'][f'j1_ct1_eps{eps:g}']
        cell=rec['raw_reset_over_warm']
        y=cell['median']
        lo,hi=cell['ci95']
        ok=rec['eligible']
        c=teal if ok else amber
        b.errorbar(x,y,yerr=[[y-lo],[hi-y]],fmt='o',mfc=c if ok else 'white',
                   mec=c,ms=8,mew=2,capsize=6,ecolor=c,elinewidth=2)
        b.text(x,hi+.40,f'{y:.2f}×',color=c,ha='center',weight='bold')
    b.set_xlim(-.42,3.42)
    b.set_ylim(0,10)
    b.set_xticks(range(4),[r'$10^{-3}$',r'$10^{-5}$',r'$10^{-7}$',r'$10^{-9}$'])
    b.set_xlabel('Common absolute and relative tolerance',labelpad=6)
    b.text(0,-.295,'○  Outside screen',color=amber,transform=b.transAxes,weight='bold',fontsize=9)
    b.text(.49,-.295,'●  Both arms pass',color=teal,transform=b.transAxes,weight='bold',fontsize=9)
    buf=BytesIO()
    fig.savefig(buf,format='svg',metadata={'Date':None})
    with out.open('xb') as f:
        for line in buf.getvalue().splitlines():
            f.write(line.rstrip()+b'\n')
    plt.close(fig)

if __name__=='__main__':
    ap=argparse.ArgumentParser()
    ap.add_argument('results',type=Path)
    ap.add_argument('output',type=Path)
    args=ap.parse_args()
    plot(args.results,args.output)
