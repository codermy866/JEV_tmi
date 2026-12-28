from observation_sufficiency import figures as f
from .subspace import *
import matplotlib.pyplot as plt
f.out=D
def run():
 c=[f.navy,f.teal,f.red,f.gold]
 a=f.get('influence').set_index('m').loc[['R0','Entropy','Smooth','R4']]
 f.fig('What predicts the impact of frame deletion?')
 x=np.arange(4)
 for i,k in enumerate(['weight','gradient']):f.a.bar(x+(i-.5)*.34,a[k],.33,color=c[i],label=['Attention weight','Absolute Jacobian'][i])
 f.a.set(xticks=x,xticklabels=['ABMIL','Entropy','Smoothness','FullVar'],ylim=(0,1.25),ylabel='Within-patient rank correlation')
 f.a.legend(ncol=2);f.save(1)
 f.fig('Schematic   |   Sampling-structured Jacobian regularization')
 ax=f.a;ax.set_axis_off();ax.set(xlim=(0,1),ylim=(0,1))
 for i,(x,y,txt) in enumerate([(.13,.78,'12 sites × 10 frames\nFrozen embeddings'),(.5,.78,'Frame scores and values\nGlobal softmax'),(.87,.78,'OCT + fixed prior\nBinary loss'),(.5,.42,'Score derivative\n$g_i=w_i(v_i-z)$'),(.18,.13,'Within-site contrasts\nPenalize squared norm'),(.82,.13,'Site means\nNo direct penalty')]):
  ax.text(x,y,txt,ha='center',va='center',bbox=dict(boxstyle='round,pad=.6',ec=c[0 if i<3 else 1],fc='#f4f8fb'))
 for x,y,r,s in [(.26,.78,.34,.78),(.66,.78,.76,.78),(.5,.64,.5,.56),(.4,.33,.28,.23),(.6,.33,.72,.23)]:ax.annotate('',xy=(r,s),xytext=(x,y),arrowprops=dict(arrowstyle='->',color=f.navy))
 f.save(2)
 h=f.get('Table2').set_index('m')
 f.f,axes=plt.subplots(1,2,figsize=(7.2,3),layout='constrained')
 ax=axes[0];q=h.loc[['R0','R4','R3m','R5m','R8m']]
 x=np.arange(5)
 for j,k in enumerate(['within','between']):ax.bar(x+(j-.5)*.36,q[k],.35,color=c[j],label=k.capitalize())
 ax.set(yscale='log',ylabel='Mean squared norm (log scale)',xticks=x,xticklabels=q.index,title='A   |   Absolute energies');ax.legend()
 ax=axes[1];p=h.loc[['R4','b25','b50','R3m']];xx=[0,.25,.5,1]
 ax.plot(xx,p.auc,'o-',color=c[0]);ax.set(xticks=xx,xlabel='Between-site penalty weight',ylabel='AUROC',title='B   |   Matched intervention')
 bx=ax.twinx();bx.plot(xx,p.correction,'s--',color=c[2]);bx.set_ylabel('Correction rate',color=c[2]);bx.tick_params(colors=c[2])
 f.save(3)
 f.f,axes=plt.subplots(1,2,figsize=(7.3,3),layout='constrained')
 for ax,cols,name in zip(axes,['c','kind'],['Hospital','Sampling']):
  t=f.get('centers' if cols=='c' else 'Table3')
  p=t[t.m=='R4'].set_index(['tag',cols]).auc-t[t.m=='R10'].set_index(['tag',cols]).auc;p=p.unstack()
  ma=abs(p.values).max();ax.imshow(p,cmap='RdBu',vmin=-ma,vmax=ma,aspect='auto')
  for (i,j),v in np.ndenumerate(p.values):ax.text(j,i,f'{v:+.3f}',ha='center',va='center',fontsize=6,color='white' if abs(v)>.6*ma else 'black')
  ax.set(xticks=range(len(p.columns)),yticks=range(len(p)),yticklabels=p.index,title=name+'   |   AUROC difference')
  ax.set_xticklabels(p.columns,rotation=45,ha='right')
 f.f.suptitle('FullVar minus uniform pooling with variance regularization',fontsize=10)
 f.save(4)
if __name__=='__main__':run()
