"""Export the signed seed-level comparison of initialization protocols."""
from statistics import mean
from pathlib import Path
import matplotlib
matplotlib.use("Agg")
from matplotlib import pyplot as plt
from .audit import rows


def main():
    out = Path(__file__).resolve().parents[1] / "results" / "figures"
    out.mkdir(exist_ok=True)
    plt.rcParams.update({"pdf.fonttype":42, "font.size":8.3, "text.color":"#192d44",
                         "axes.spines.top":False, "axes.spines.right":False,
                         "axes.spines.left":False, "axes.spines.bottom":False})
    fig, axes = plt.subplots(1,2,figsize=(4.65,1.84),sharex=True,sharey=True)
    for ax, data, title in zip(axes,[rows("independent","talk"),rows("paired")],
                               ["Original initialization","Matched initialization"]):
        ax.set_title(title,fontsize=9,weight='bold',pad=8)
        ax.axvline(0,color='#607284',lw=.9)
        for i, key in enumerate(['G_M_pp','D_M_pp','G_D_pp']):
            vals = [float(r[key]) for r in data]
            y=2-i
            ax.plot([min(vals),max(vals)],[y,y],color='#b4c4d3',lw=1.35)
            for j,(m,c) in enumerate(zip(['o','s','^'],['#1750a8','#b34605','#007664'])):
                ax.plot(vals[j],y+(1-j)*.16,color=c,marker=m,ms=4.3,
                        lw=0,label='Seed '+str(42+j) if i==0 else None)
            ax.text(.57,y,f'{mean(vals):+.2f}',va='center',ha='left',fontsize=8,weight='bold')
        ax.tick_params(length=0,pad=3)
        ax.set(yticks=[2,1,0],yticklabels=['G − M','D − M','G − D'],
               xlim=(-.72, .96),ylim=(-.43,2.43),xticks=[-.6,-.3,0,.3,.6])
    fig.subplots_adjust(left=.107,right=.998,bottom=.30,top=.8,wspace=.05)
    fig.legend(*axes[0].get_legend_handles_labels(),loc='lower center',ncol=3,
               frameon=False,handletextpad=.15,borderpad=0)
    fig.savefig(out/'contrasts.pdf')
    plt.close(fig)


if __name__ == "__main__":
    main()
