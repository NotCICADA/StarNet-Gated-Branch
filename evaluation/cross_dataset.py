"""Rebuild the paired checkpoint plot from integer correct counts (no training)."""
from pathlib import Path
from statistics import mean, stdev
import csv
import matplotlib as mpl
mpl.use('Agg')
import matplotlib.pyplot as plt

root=Path(__file__).resolve().parents[1]/"results"
out=root/'figures'
def load(name):
    with (root/'data'/(name+'.csv')).open(encoding='utf-8-sig',newline='') as f:
        return list(csv.DictReader(f))
def curves():
    for dataset,name in [('CIFAR-10','snapshots'),('CIFAR-100','c100_deletion')]:
        records=load(name)
        for contrast in ('G-D','D-M'):
            a,b=contrast.split('-')
            for ep in sorted(set(int(r['epoch']) for r in records)):
                rows=sorted((r for r in records if int(r['epoch'])==ep),key=lambda r:int(r['seed']))
                assert [r['seed'] for r in rows]==['42','43','44']
                diffs=[(int(r[a])-int(r[b]))/50 for r in rows]
                matches=[r for r in load('c100_timing_of_deletion') if r['dataset']==dataset and int(r['epoch'])==ep and r['contrast']==contrast]
                assert len(matches)==1
                assert all(abs(float(matches[0][k])-v)<1e-9 for k,v in zip(('seed42','seed43','seed44','mean','sd'),diffs+[mean(diffs),stdev(diffs)]))
                yield dataset, contrast, ep, mean(diffs)

def plot():
    data=list(curves())
    assert len(data)==36
    mpl.rcParams.update({'font.family':'DejaVu Sans','font.size':8.5,'pdf.fonttype':42,'svg.fonttype':'none',
                         'axes.spines.top':False,'axes.spines.right':False,'axes.spines.left':False,'axes.spines.bottom':False,
                         'axes.labelcolor':'#192E46','text.color':'#192E46','axes.titleweight':'bold'})
    fig,axes=plt.subplots(1,2,figsize=(7.15,2.12))
    fig.subplots_adjust(left=.07,right=.985,bottom=.22,top=.72,wspace=.24)
    for ax,contrast,title,ylim,yticks in zip(axes,['G-D','D-M'],
        ['(a) Cost of removal (G − D)','(b) Gap after removal (D − M)'],
        [(-.55,11.1),(-10.3,.58)],[[0,2,4,6,8,10],[-10,-8,-6,-4,-2,0]]):
        ax.set_axisbelow(True)
        ax.grid(axis='y',color='#D8E0E8',linewidth=.55)
        ax.axhline(0,linewidth=.85,color='#5A6B80')
        ax.set_title(title,fontsize=9.3,pad=5)
        ax.set_xlabel('Epoch',labelpad=2)
        ax.set_ylabel('Top-1 gap (pp)',labelpad=3)
        ax.set(xlim=(6,205),xticks=[10,50,100,150,200],ylim=ylim,yticks=yticks)
        ax.tick_params(colors='#25384B',length=0,pad=3,labelsize=8)
        for ds,color,marker,style in [('CIFAR-10','#185DB7','o','-'),('CIFAR-100','#B7430B','s','--')]:
            x,y=zip(*[(e,v) for d,k,e,v in data if k==contrast and d==ds])
            ax.plot(x,y,ls=style,color=color,marker=marker,ms=4,lw=1.6,mec='white',mew=.5,label=ds)
    fig.legend(*axes[0].get_legend_handles_labels(),loc='upper center',bbox_to_anchor=(.5,1.05),ncol=2,frameon=False,handlelength=2.4)
    out.mkdir(exist_ok=True)
    for ext in ('pdf','svg','png'):
        fig.savefig(out/('cross_dataset.'+ext),bbox_inches='tight',pad_inches=.025,dpi=350,facecolor='white')
    plt.close(fig)
if __name__=='__main__':
    plot()
