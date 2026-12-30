from pathlib import Path
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.ticker import PercentFormatter
D=Path('results/site_transfer')
ink='#173047'
teal='#05786D'
red='#BC5939'
gray='#657785'
plt.rcParams.update({'font.size':10,'text.color':ink,'axes.labelcolor':ink,'axes.titleweight':'bold',
    'axes.titlecolor':ink,'axes.spines.top':False,'axes.spines.right':False,'axes.spines.left':False,
    'axes.spines.bottom':False,'xtick.color':gray,'ytick.color':gray,'xtick.major.size':0,
    'ytick.major.size':0,'axes.axisbelow':True,'pdf.fonttype':42})
def plot():
    q=pd.read_csv(D/'paired.csv')
    fig,axs=plt.subplots(1,3,figsize=(15,6.4))
    fig.subplots_adjust(left=.15,right=.97,top=.81,bottom=.22,wspace=.58)
    for i,(a,fam,k,title) in enumerate(zip(axs[:2],['topology','transfer'],['auc','mid_sd'],
            ['A    Scan structure','B    Hospital score shift'])):
        u=q[(q.family==fam)&(q.metric==k)]
        if i==1:u=u[u.ref=='R4']
        u=u.sort_values(['method','ref'])
        yy=np.arange(len(u))[::-1]
        a.axvline(0,lw=1.2,color=gray,ls='--')
        for h,(_,r) in zip(yy,u.iterrows()):
            color=teal if r.holm<.05 else gray
            a.plot([r.low,r.high],[h,h],c=color,lw=2)
            a.scatter([r['diff']],[h],color=color,zorder=3,s=52)
        a.set_yticks(yy,[x+' vs '+('FullVar' if y=='R4' else y) for x,y in zip(u.method,u.ref)])
        a.set_ylim(-.5,len(u)-.5)
        a.set_title(title,pad=18,loc='left')
        a.set_xlabel(['AUROC difference (higher is better)','Midpoint SD difference (lower is better)'][i],labelpad=10)
        a.locator_params(axis='x',nbins=4)
        a.grid(axis='y',c='#E0E7EA')
    ax=axs[2]
    pol=pd.read_csv(D/'policies.csv')
    pol=pol[pol.method=='R4'].set_index('policy').loc[['Pool','Equal','Budget','HalfRisk','Worst']]
    y=np.arange(len(pol))[::-1]
    for col,c,label,j in [('se',teal,'Mean sensitivity',.18),('min_se',gray,'Lowest sensitivity',0),('sp',red,'Mean specificity',-.18)]:
        ax.scatter(pol[col],y+j,c=c,label=label,s=47)
    ax.set_yticks(y,pol.index)
    ax.legend(loc='upper left',bbox_to_anchor=(-.05,-.065),frameon=False,fontsize=9,ncol=1)
    ax.set_xlim(0,1.02)
    ax.xaxis.set_major_formatter(PercentFormatter(1,0))
    ax.grid(axis='x',c='#E0E7EA')
    ax.set_title('C    FullVar operating points',pad=18,loc='left')
    fig.suptitle('Cervical OCT    |    Separating ranking, score shifts and thresholds',x=.045,y=.95,ha='left',weight='bold',size=17)
    fig.text(.05,.05,'A–B   Paired 95% intervals, 10,000 patient resamples. Teal indicates Holm-adjusted p < 0.05.\nC   Thresholds use four source hospitals. Each external hospital contributes equally.',size=9,c=gray)
    for ext in ['pdf','png']:fig.savefig(D/('evidence.'+ext),dpi=185)
    plt.close(fig)
if __name__=='__main__':plot()
