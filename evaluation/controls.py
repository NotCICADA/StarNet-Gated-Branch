"""Vector plots for the ablation with zero initialization and BN refresh."""
from .figures import base, save, plt, np, csv, blue, red, teal, grid, gray, ink

def read(name):
    with (base / 'data_extra' / (name+'.csv')).open(encoding='utf-8-sig') as f:
        return list(csv.DictReader(f))

def draw():
    data, intervals = read('trajectory'),read('progress_intervals')
    f=plt.figure(figsize=(6.84,2.00))
    spec=f.add_gridspec(1,4,width_ratios=[2.2,1,1,1],left=.072,right=.982,bottom=.19,top=.76, wspace=.42)
    a=f.add_subplot(spec[0])
    epochs=[50,100,150,200]
    for num,den,c,m,ls in [('G','D',teal,'o','-'),('Z','ZD',blue,'s','--')]:
        v=[np.mean([100*(int(r[num])-int(r[den]))/int(r['n']) for r in data if int(r['epoch'])==e]) for e in epochs]
        print(num,den,v)
        a.plot(epochs,v,label=num+' − '+den,color=c,linestyle=ls,marker=m,ms=4.3,mec='white',mew=.55)
    a.grid(axis='y',color=grid,lw=.6)
    a.set(xlabel="Training epoch",ylabel="Cost of deletion (pp)",xticks=epochs,yticks=[0,2,4,6],ylim=(-.5,7.65),xlim=(40,210))
    a.legend(loc='upper right',bbox_to_anchor=(1.05,1.08),handlelength=1.55,handletextpad=.4)
    seeds=['42','43','44']
    for j,(ds,gap,title) in enumerate([('10','D-M','CIFAR-10'),('100','D-M','CIFAR-100'),('10','ZD-M','CIFAR-10')]):
        ax=f.add_subplot(spec[j+1])
        pair=[r for r in intervals if r['dataset']==ds and r['contrast']==gap]
        assert len(pair)==2
        ax.set(ylim=(-1.55,.65),yticks=[-1.5,-1,-.5,0,.5],xticks=[0,1],xticklabels=['Original','Aug.'],xlim=(-.28,1.28))
        ax.grid(axis='y',lw=.5,color=grid)
        ax.axhline(0,ls='--',lw=.7,c=gray)
        for k,(s,c,m) in enumerate(zip(seeds,[red,blue,teal],['o','s','^'])):
            ax.plot([0,1],[float(r['seed'+s]) for r in pair],marker=m,color=c,label='Seed '+s,lw=1.25,ms=4.65,mec='white',mew=.45)
        ax.set_title(title+'   '+gap.replace('-','−'),fontsize=7.1,pad=3)
        if j:ax.tick_params(labelleft=False)
        else: handles,labels=ax.get_legend_handles_labels()
    f.text(.02,.937,'(a)  Removing the gate',fontsize=8.6,weight='bold')
    f.text(.398,.937,'(b)  Gap to direct training (pp)',fontsize=8.6,weight='bold')
    f.legend(handles,labels,ncol=3,loc='center right',bbox_to_anchor=(1,.954),handlelength=1.2,handletextpad=.4,columnspacing=.8,fontsize=7.1)
    save(f,'controls')
    plt.close(f)
if __name__=="__main__": draw()
