"""Generate all vector artwork from the evidence subset supplied with the paper."""
from pathlib import Path
import csv, hashlib
import matplotlib as mpl
mpl.use("Agg")
from matplotlib import pyplot as plt
from matplotlib.patches import FancyBboxPatch
import numpy as np
base=Path(__file__).resolve().parents[1]/"results"
out=base/"figures"
out.mkdir(exist_ok=True)
def rows(k):
    with (base/"data"/(k+".csv")).open(encoding="utf-8-sig",newline="") as f:
        return list(csv.DictReader(f))
ink="#152634"; blue="#184eac"; red="#b9440a"; teal="#007865"; gray="#536471"; grid="#d7dee4"
mpl.rcParams.update({"font.family":"DejaVu Sans","font.size":8,"pdf.fonttype":42,"ps.fonttype":42,
 "axes.labelcolor":ink,"text.color":ink,"xtick.color":gray,"ytick.color":gray,
 "axes.titleweight":"bold","axes.titlesize":8.6,"axes.labelsize":7.7,
 "xtick.labelsize":7.4,"ytick.labelsize":7.4,"legend.fontsize":7.5,
 "axes.spines.right":False,"axes.spines.top":False,"axes.edgecolor":grid,"axes.linewidth":.7,
 "xtick.major.size":2.2,"ytick.major.size":2.2,"legend.frameon":False,"lines.linewidth":1.35,
 "hatch.linewidth":.55,"mathtext.fontset":"dejavusans","axes.axisbelow":True})
def save(f,tag):
    f.savefig(out/(tag+".pdf"),metadata={"Creator":"StarNet project","CreationDate":None,"ModDate":None})
    plt.close(f)
def box(ax,x,y,w,h,s,c,fc):
    ax.add_patch(FancyBboxPatch((x,y),w,h,boxstyle="round,pad=0.012,rounding_size=0.035",
                               lw=.85,fc=fc,ec=c))
    ax.text(x+w/2,y+h/2,s,ha="center",va="center",fontsize=8,color=c,weight="bold")
def arrow(ax,x1,y1,x2,y2,c=gray):
    ax.annotate("",(x2,y2),(x1,y1),arrowprops=dict(arrowstyle="-|>",color=c,lw=.95,shrinkA=1,shrinkB=1,mutation_scale=8))
def overview():
    f=plt.figure(figsize=(6.84,1.70))
    a=f.add_axes([0,0,1,1])
    a.set(xlim=(0,6.84),ylim=(0,1.7))
    a.axis("off")
    a.text(.02,1.53,"(a) Fusion inside each block",fontsize=8.8,weight="bold")
    a.text(.03,1.29,r"$p=\mathrm{ReLU6}(a(h))\odot b(h),\quad t=c(h)$",fontsize=8.25)
    for j,(k,c,b,expr) in enumerate([
        ("M",blue,"Two branches",r"$p$"),("A",red,"Direct product",r"$p\odot t$"),
        ("G",teal,"Bounded gate",r"$p\odot(1+0.5\,\tanh t)$"),("W",gray,"Wider branches",r"$p$  (larger width)")]):
        y=1.04-.276*j
        a.text(.04,y,k,color=c,weight="bold",va="center",fontsize=8.3)
        a.text(.28,y,b,va="center",fontsize=7.7)
        a.text(1.60,y,expr,color=c,va="center",fontsize=7.9)
    a.plot([3.22,3.22],[.05,1.62],lw=.8,c=grid)
    a.text(3.39,1.53,"(b) Two comparisons after training",fontsize=8.8,weight="bold")
    box(a,3.43,.84,1.20,.37,"Train M",blue,"#eef4ff")
    box(a,3.43,.18,1.20,.37,"Train G",teal,"#eaf7f3")
    box(a,5.55,.84,1.15,.37,"M   Direct",blue,"#eef4ff")
    box(a,5.55,.18,1.15,.37,"D   Deleted",red,"#fff2e8")
    arrow(a,4.65,1.025,5.52,1.025)
    arrow(a,4.65,.365,5.52,.365)
    a.text(5.08,1.11,"keep",ha="center",color=gray,fontsize=7.3)
    a.text(5.08,.465,"delete",ha="center",color=gray,fontsize=7.3)
    a.plot([4.035,4.035],[.59,.79],ls=":",lw=1.3,c=ink)
    a.text(4.16,.699,"same start*",va="center",fontsize=7.1)
    a.plot([6.125,6.125],[.59,.79],ls=":",lw=1.3,c=ink)
    a.text(5.98,.699,"D vs. M",va="center",ha="right",fontsize=7.1)
    save(f,"design")
def failure():
    f,axs=plt.subplots(1,2,figsize=(6.84,1.97),gridspec_kw={"width_ratios":[1,1.08]})
    f.subplots_adjust(left=.080,right=.985,bottom=.185,top=.82,wspace=.61)
    ax=axs[0]
    d=rows("layers")
    for e,c,m,l in [(114,blue,"o","--"),(115,red,"s","-")]:
        vals=[float(next(q for q in d if q["mode"]=="BF16" and int(q["epoch"])==e and q["node"]==f"B{i}.abc")["finite_peak"]) for i in range(1,5)]
        ax.plot([1,2,3,4],np.log10(vals),m+l,c=c,ms=4,label=f"Epoch {e}")
    ax.set(ylim=(-1,24),yticks=[0,5,10,15,20],xlim=(.8,4.2),ylabel=r"$\log_{10}$ peak magnitude")
    ax.set_xticks([1,2,3,4],["Block 1","Block 2","Block 3","Block 4"])
    ax.grid(axis="y",color=grid,lw=.65)
    ax.legend(loc="upper left",borderaxespad=.1,handlelength=1.5)
    ax.set_title("(a) Finite products before block 5",loc="left",pad=6)
    ax=axs[1]
    ax.set_title("(b) First nonfinite value by image",loc="left",pad=6)
    coords=np.arange(4)[::-1]
    for offset,mode,c in [(.17,"BF16",blue),(-.17,"FP32",teal)]:
        t=next(q for q in rows("r2_onset") if q["epoch"]=="115" and q["mode"]==mode)
        a=[int(t[k]) for k in ("B5.abc","B5.project.bn","norm","pool")]
        assert sum(a)==int(t["bad"])
        ax.barh(coords+offset,a,height=.29,color=c,label=mode,hatch="" if offset>0 else "////",edgecolor="white",lw=.1)
        for v,p in zip(a,coords+offset):
            ax.text(v+11,p,str(v),ha="left",va="center",fontsize=7.1,color=c,weight="bold")
    ax.set(xlim=(0,735),xticks=[0,200,400,600],ylim=(-.54,3.53))
    ax.set_yticks(coords,["Block 5 product","Projection BN","Final BN","Global pool"])
    ax.grid(axis="x",color=grid,lw=.65)
    ax.legend(loc="center right",bbox_to_anchor=(1,.52),borderpad=.1,handlelength=1.2)
    save(f,"failure")
def trajectory():
    f,(a,b)=plt.subplots(1,2,figsize=(6.84,2.08),gridspec_kw={"width_ratios":[1.31,1]})
    f.subplots_adjust(left=.065,right=.982,bottom=.235,top=.82,wspace=.38)
    d=rows("snapshots_mean")
    a.set_title("(a) Deletion at nine checkpoints",loc="left",pad=6)
    a.axhline(0,color=gray,lw=.75)
    for k,c,m,l in [("G_D",teal,"o-","G − D"),("D_M",red,"s--","D − M")]:
        x=[int(t["epoch"]) for t in d]
        y=[float(t[k+"_pp_mean"]) for t in d]
        a.plot(x,y,m,label=l,color=c,ms=4)
    a.set(xlabel="Epoch",ylabel="Mean gap (pp)",xlim=(5,205),xticks=[10,50,100,150,200],ylim=(-8.6,9.2),yticks=[-8,-4,0,4,8])
    a.grid(axis="y",color=grid,lw=.55)
    a.legend(loc="upper right",ncol=2,handlelength=1.45,columnspacing=.85,borderpad=.2)
    b.set_title("(b) Paired gaps at epoch 200",loc="left",pad=6)
    b.axvline(0,color=gray,lw=.9)
    d=rows("exit_final")
    for j,(row,m,c) in enumerate(zip(d,["o","s","^"],[blue,red,teal])):
        v=[float(row[k]) for k in ("D_M_pp","G_D_pp","P_D_pp")]
        b.scatter(v,np.array([2,1,0])+.15*(1-j),s=22,marker=m,color=c,label=row["seed"],zorder=3)
    b.set(xlim=(-.7,.32),xticks=[-.6,-.4,-.2,0,.2],xlabel="Gap (pp)",ylim=(-.42,2.9))
    b.set_yticks([2,1,0],["D − M","G − D","P − D"])
    b.grid(axis="x",color=grid,lw=.55)
    b.legend(loc="upper center",ncol=3,borderaxespad=.05,handletextpad=.1,columnspacing=.8,handlelength=1)
    save(f,"trajectory")
def latency():
    f,axs=plt.subplots(1,2,figsize=(6.84,1.74))
    f.subplots_adjust(left=.055,right=.99,bottom=.245,top=.83,wspace=.21)
    for ax,device,title in zip(axs,["PC4_5600H","historical_i9_13900HX"],["(a) Ryzen 5 5600H  /  WSL2","(b) Core i9-13900HX  /  Windows"]):
        d=[r for r in rows("latency") if r["device"]==device]
        assert len(d)==5 and d[-1]["trial"]=="pooled"
        ax.set_title(title,loc="left",pad=5)
        ax.set(ylim=(-.53,2.55),xlim=(2.16,4.08),xticks=[2.25,2.75,3.25,3.75],xlabel="Single-image P95 (ms)")
        ax.set_yticks([2,1,0],["G","D","M"])
        ax.grid(axis="x",color=grid,lw=.6)
        for i,(k,c) in enumerate(zip("GDM",[teal,red,blue])):
            y=2-i
            rr=[float(r[k+"_p95"]) for r in d]
            ax.plot([min(rr[:4]),max(rr[:4])],[y,y],color=c,lw=1)
            ax.scatter(rr[:4],np.array([.19,.065,-.065,-.19])+y,s=15,facecolor="white",edgecolor=c,lw=.85,zorder=3)
            ax.scatter(rr[4],y,s=30,c=c,marker="D",zorder=4)
            right=max(rr)<3.51
            ax.text(max(rr)+.09 if right else min(rr)-.09,y,f"{rr[4]:.3f}",ha="left" if right else "right",va="center",fontsize=7.7,color=c,weight="bold")
    save(f,"latency")
def stages():
    x=rows("stage")
    d={r["model"]:int(r["review_correct"]) for r in x}
    f,a=plt.subplots(figsize=(3.27,1.60))
    f.subplots_adjust(left=.32,right=.95,bottom=.3,top=.96)
    for name,y,k in zip(["Early","Late","All","None"],[3,2,1,0],["early","late","G","D"]):
        v=d[k]-d["D"]
        a.barh(y,v,height=.47,color=teal if v>=0 else red)
        a.text(v+.55 if v>=0 else v-.55,y,f"{v:+d}" if v else "0",va="center",ha="right" if v<0 else "left",fontsize=8,weight="bold")
    a.axvline(0,c=gray,lw=.7)
    a.set(yticks=[3,2,1,0],yticklabels=["Only 1–2","Only 3–5","All five","None"],xlim=(-5.6,17.2),xticks=[-4,0,4,8,12,16],xlabel="Net correct vs. no gates")
    a.grid(axis="x",color=grid,lw=.5)
    save(f,"stages")
def outcomes():
    names="airplane car bird cat deer dog frog horse ship truck".split()
    items={int(r["id"]):r for r in rows("stage_ids")}
    examples=np.load(base/'data/examples.npz',allow_pickle=False)
    f=plt.figure(figsize=(6.84,2.14))
    def text_at(x,y,s,w="normal",c=ink,fs=7.7,ha="center"):
        f.text(x/6.84,y/2.14,s,fontsize=fs,va="center",ha=ha,color=c,weight=w)
    text_at(.03,2,"(a) Three outcomes of deleting the gate","bold",fs=8.65,ha="left")
    text_at(4.04,2,"(b) Changes in correctness","bold",fs=8.65,ha="left")
    for y,s in [(.86,"Image ID"),(.64,"Truth"),(.42,"G"),(.20,"D")]:
        text_at(.03,y,s,ha="left",c=gray)
    for j,(i,img,s,c) in enumerate(zip(examples['ids'],examples['rgb'],
                           ['Lost','Gained','Still wrong'],[red,teal,gray])):
        x=1.07+1.025*j
        ax=f.add_axes([(x-.32)/6.84,.985/2.14,.64/6.84,.64/2.14])
        ax.imshow(img,interpolation='none')
        ax.axis("off")
        text_at(x,1.78,s,"bold",c)
        r=items[int(i)]
        text_at(x,.86,str(i),c=gray)
        for y,k in [(.64,"label"),(.42,"G"),(.20,"D")]:
            text_at(x,y,names[int(r[k])],"bold" if k=="label" else "normal")
    ax=f.add_axes([4.65/6.84,.34/2.14,2.06/6.84,1.35/2.14])
    d=[r for r in rows("confusion_pairs") if r["left"]=="G" and r["right"]=="D" and r["label"]!="all"]
    y=np.arange(10)[::-1]
    ax.barh(y,[-int(r["left_only"]) for r in d],color=red,height=.66)
    ax.barh(y,[int(r["right_only"]) for r in d],color=teal,height=.66)
    ax.axvline(0,color=ink,lw=.7)
    ax.set(xlim=(-8,8),ylim=(-.5,9.5),yticks=y,yticklabels=names)
    ax.tick_params(axis='both',labelsize=7.0,pad=2,length=1.5)
    ax.set_xticks([-8,-6,-4,-2,0,2,4,6,8],['8','6','4','2','0','2','4','6','8'])
    ax.grid(axis='x',color=grid,lw=.6)
    text_at(5.16,1.80,'Lost','bold',red,fs=7.4)
    text_at(6.2,1.80,'Gained','bold',teal,fs=7.4)
    save(f,'outcomes')
def curves():
    f,axes=plt.subplots(1,3,figsize=(6.84,1.86),sharey=True)
    f.subplots_adjust(left=.078,right=.975,bottom=.25,top=.84,wspace=.16)
    for seed,a in zip([42,43,44],axes):
        d=[r for r in rows('curves') if int(r['seed'])==seed]
        assert [int(r['epoch']) for r in d]==list(range(1,201))
        for k,c,l in [('M',blue,'-'),('S',red,'--')]:
            a.plot(range(1,201),[int(r[k])/50 for r in d],l,c=c,lw=1.0,label=k)
        a.set(ylim=(40,96),yticks=[40,60,80,90],xlim=(1,200),xticks=[1,50,100,150,200],xlabel="Epoch")
        a.grid(axis='y',color=grid,lw=.6)
        a.set_title('Seed '+str(seed),loc='left',pad=4)
        a.legend(loc='lower right',ncol=2,columnspacing=.65,handlelength=1.6)
    axes[0].set_ylabel("Validation Top-1 (%)")
    save(f,'curves')
if __name__=="__main__":
    overview()
    failure()
    trajectory()
    latency()
    stages()
    if (base/"data/examples.npz").is_file(): outcomes()
    curves()
