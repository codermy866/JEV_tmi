from . import figures as f
import numpy as np,pandas as pd
from pathlib import Path
f.out=Path('results/selective_invariance')
colors=[f.navy,f.teal,f.red,f.gold,'#664d8e']
def fig(title):
 f.fig(title);return f.a
def bars(title,names,sets,ylabel,n):
 a=fig(title);x=np.arange(len(names));width=.78/len(sets)
 for j,(name,data) in enumerate(sets.items()):a.bar(x+(j-(len(sets)-1)/2)*width,data,width*.96,label=name,color=colors[j])
 a.set_xticks(x,names);a.set_ylabel(ylabel);a.set_ylim(0,a.get_ylim()[1]*1.2);a.legend(ncol=len(sets),loc='upper center');f.save(n)
def run():
 names=['ABMIL','FullVar 0.1','FullVar 0.5','Exact','Research','Deploy']
 ms=[2,5,6,9,50,51]
 h=f.main(f.get('summary')).set_index('m')
 z=h.loc[ms]
 u=pd.read_csv('results/observation_sufficiency/phenomenon_summary.csv').set_index('m').loc[[2,6,7,17]]
 bars('Deletion effects and two instance rankings',names[:4],{'Attention':u.att_drop,'Absolute sensitivity':u.g_drop},'Mean within-patient Spearman correlation',1)
 bars('Stable predictions can be incorrect',names,{'Certified correct':100*z.ca5,'Stable error':100*z.stable,'Stable FN among positives':100*z.stableFN},'Percent at five frames per site',2)
 bars('OCT corrects some base decisions and damages others',names,{'Correction among base errors':100*z.correction,'Damage among correct base decisions':100*z.damage},'Conditional rate (%)',3)
 bars('Opposing changes in classification loss',names,{'Harmful':z.harm,'Beneficial magnitude':z.benefit,'Net':z.net},'Mean NLL change at five frames per site',4)
 g=f.get('gradient_conflict').query("m==6 and reg==6")
 a=fig('Classification and variance gradients during FullVar training')
 for name,col in zip(['all','shared','attention','value'],colors):
  p=g[g.block==name].groupby('epoch').conflict.mean()
  a.plot(p.index,p.values*100,'o-',label=name.capitalize(),color=col)
 a.set(xticks=[1,10,20],ylabel='Batches with negative inner product (%)',xlabel='Epoch',ylim=(-3,126));a.legend(ncol=4,loc='upper center');f.save(5)
 a=fig('Schematic   |   Fixed classifier and selective training objectives')
 a.set_axis_off();a.set(xlim=(0,1),ylim=(0,1))
 for j,(text,x,y) in enumerate([('12 sites × 10 frames\nFrozen features',.15,.74),('Frame-wise head\nScore and value',.5,.74),('Global pooling\nAdd base logit',.85,.74),('Source-only teacher\nDirectional weights',.15,.25),('Variance or\npositive loss excess',.5,.25),('Classification loss\n+ regularizer',.85,.25)]):
  col=colors[0 if j<3 else 1];a.text(x,y,text,ha='center',va='center',color=col,bbox=dict(boxstyle='round,pad=.7',fc='#f5f9fc',ec=col))
 for x,y,r,s in [(.28,.74,.37,.74),(.63,.74,.72,.74),(.29,.25,.37,.25),(.63,.25,.71,.25),(.5,.60,.5,.39),(.85,.60,.85,.39)]:
  a.annotate('',xy=(r,s),xytext=(x,y),arrowprops=dict(arrowstyle='->',color=f.navy))
 a.text(.5,.02,'Teacher weights apply only to directional variants. No teacher is required at inference.',ha='center')
 f.save(6)
 a=fig('Full-input discrimination and sampling harm')
 r=h.drop(index=[0,1]).sort_values('harm')
 a.scatter(r.harm,r.auc,color='#a3b8c7',s=14)
 p=r[r.auc.cummax()==r.auc];a.step(p.harm,p.auc,where='post',color=f.teal,alpha=.8)
 for j,m in enumerate([5,6,50,51]):a.scatter(h.loc[m,'harm'],h.loc[m,'auc'],label=names[ms.index(m)],s=35,color=colors[j])
 a.set(xlabel='Harmful loss change (lower is better)',ylabel='AUROC');a.legend(ncol=2);f.save(7)
 q=f.get('centers').query('mode=="all"')
 g=q[q.m==50].set_index(['tag','center']).harm/q[q.m==5].set_index(['tag','center']).harm
 tab=(1-g.unstack())*100
 a=fig('Harm reduction relative to FullVar 0.1 by representation and hospital (%)')
 a.grid(False);mx=abs(tab.values).max()
 im=a.imshow(tab,cmap='RdBu',aspect='auto',vmin=-mx,vmax=mx)
 for (i,j),v in np.ndenumerate(tab.values):a.text(j,i,f'{v:+.1f}',ha='center',va='center',color='white' if abs(v)>.55*mx else 'black')
 a.set(xticks=range(len(tab.columns)),xticklabels=tab.columns,yticks=range(len(tab)),yticklabels=tab.index)
 f.f.colorbar(im,ax=a);f.save(8)
if __name__=='__main__':run()
