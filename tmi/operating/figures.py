from pathlib import Path
import numpy as np
import pandas as pd
import matplotlib as mpl
mpl.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.ticker import PercentFormatter
D=Path('results/operating')
ink='#182F42'
blue='#086C79'
amber='#CA643E'
gray='#637489'
mpl.rcParams.update({'font.size':10,'text.color':ink,'axes.labelcolor':ink,'axes.titleweight':'bold',
                     'axes.titlecolor':ink,'axes.spines.top':False,'axes.spines.right':False,
                     'axes.spines.left':False,'axes.spines.bottom':False,'figure.facecolor':'white',
                     'xtick.color':gray,'ytick.color':gray,'xtick.major.size':0,'ytick.major.size':0,
                     'pdf.fonttype':42,'axes.axisbelow':True})
def finish(fig,name,title,note):
    fig.suptitle(title,fontsize=16,x=.05,ha='left',y=.96,fontweight='bold')
    fig.text(.05,.045,note,color=gray,fontsize=9)
    for ext in ['png','pdf']:
        fig.savefig(D/f'{name}.{ext}',dpi=190)
    plt.close(fig)
def first(folder=D):
    tab=pd.read_csv(folder/'thresholds.csv')
    fig,axes=plt.subplots(1,3,figsize=(13,5))
    fig.subplots_adjust(left=.109,right=.97,top=.77,bottom=.21,wspace=.24)
    order=['enshi','jingzhou','shiyan','wuhan','xiangyang']
    for j,(ax,metric,title) in enumerate(zip(axes,['se','sp','stableFN'],['A   Sensitivity','B   Specificity','C   Stable false negatives'])):
        q=tab[tab.method=='R4'].groupby(['center','policy'])[metric].mean().unstack().loc[order]
        yy=np.arange(len(order))[::-1]
        ax.hlines(yy,q.zero,q.S90,color='#CFDCE2',lw=3)
        ax.scatter(q.zero,yy,s=66,c=amber,label='Zero logit',zorder=2)
        ax.scatter(q.S90,yy,s=55,c=blue,label='Source 90%',zorder=3)
        ax.set_yticks(yy,[i.title() for i in order] if j==0 else ['']*5)
        ax.set_title(title,loc='left',pad=16)
        ax.set_ylim(-.5,4.5)
        ax.set_xlim(-.03,1.04 if j!=2 else .65)
        ax.xaxis.set_major_formatter(PercentFormatter(xmax=1,decimals=0))
        ax.grid(axis='x',color='#E1E9EC')
        if j==0:ax.legend(frameon=False,ncol=2,loc='upper left',bbox_to_anchor=(-.04,-.105))
    finish(fig,'operating_points','FullVar  |  Changing the threshold moves both sides of the trade-off',
           'Five held-out hospitals, three seeds. Source targets were estimated without the held-out hospital. Panel C uses every admissible five-frame subset per site.')
def second():
    df=pd.read_csv(D/'summary.csv').set_index('method')
    order=['R0','R4','Weighted','R3m','Random','Permuted','Unbalanced','Orthogonal','Frame','NoVar','Oblique']
    labels=['ABMIL','FullVar','Weighted','Matched global','Random basis','Permuted hospitals','Unbalanced','Orthogonal','Framewise','Without FullVar','Oblique']
    fig,axes=plt.subplots(1,3,figsize=(13,6.5))
    fig.subplots_adjust(left=.16,right=.94,top=.82,bottom=.15,wspace=.36)
    for j,(ax,metric,title) in enumerate(zip(axes,['mid_sd','auc','worst_se90'],['A   Midpoint SD','B   AUROC','C   Lowest sensitivity'])):
        q=df.loc[order,metric]
        yy=np.arange(len(order))[::-1]
        ax.set_yticks(yy,labels if j==0 else ['']*len(yy))
        ax.axvline(q['R4'],c=blue,ls='--',lw=1)
        span=q.max()-q.min()
        for y,m,x in zip(yy,order,q):
            c={'R4':blue,'Oblique':amber}.get(m,gray)
            ax.scatter(x,y,c=c,s=48,zorder=3)
            ax.text(x+.055*span,y,f'{x:.3f}',va='center',fontsize=9,c=c)
        ax.set_xlim(q.min()-.09*span,q.max()+.31*span)
        ax.set_title(title,loc='left',pad=16)
        ax.grid(axis='y',color='#E1E9EC')
        ax.locator_params(axis='x',nbins=4)
    finish(fig,'projection_controls','Can removing hospital shifts improve the operating point?',
           'Dashed line marks FullVar. Midpoint SD measures between-hospital variation in class-balanced OCT scores. Sensitivity uses source-only thresholds.')
if __name__=='__main__':first();second()
