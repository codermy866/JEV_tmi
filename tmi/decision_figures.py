from decision_data import *
import matplotlib as mpl
mpl.use('Agg')
import matplotlib.pyplot as plt
mpl.rcParams.update({'font.size':9,'svg.fonttype':'none','axes.spines.top':False,'axes.spines.right':False,'axes.grid':True,'grid.alpha':.16,'svg.hashsalt':'dsmil'})
colors=['#086460','#bd4927','#375a9c','#705789']
def save(n):
 plt.tight_layout(pad=1.3)
 for f in ['pdf','svg','png']:
  plt.savefig(out/(n+'.'+f),dpi=600 if f=='png' else 150,bbox_inches='tight')
 plt.close()
def read(n):return pd.read_csv(out/(n+'.csv'))
def run():
 h=read('summary');h=h[h['mode']=='all'].set_index('method')
 d=read('sampling_budget');d=d[(d['mode']=='all')&(d.matched==0)]
 fig,ax=plt.subplots(2,3,figsize=(12,6.2))
 p=ax.flat
 for i in range(12):
  theta=2*np.pi*i/12
  p[0].scatter(np.cos(theta)*np.linspace(1,1.55,10),np.sin(theta)*np.linspace(1,1.55,10),s=8,color=colors[0])
 p[0].axis('equal');p[0].set_axis_off();p[0].text(0,0,'12 sites\n10 frames/site',ha='center',va='center')
 w,v,r,o=load('uniform_reg',17);g=abs(w*(v-r[:,None,None])).reshape(984,120)
 lo,hi=np.array_split(g[np.argsort(g.sum(1))],2)
 for col,sub,label in zip(colors,[lo,hi],['Lower half','Upper half']):
  p[1].plot(np.arange(1,121),np.sort(sub,axis=1)[:,::-1].mean(0),color=col,label=label)
 p[1].set(xlabel='Frame rank, identical weights = 1/120',ylabel='Mean absolute sensitivity');p[1].legend()
 a=pd.read_pickle('private/fullvar.pkl')
 for j,key in [(2,'entropy'),(3,'local_g')]:
  p[j].hexbin(a[key],np.log10(a.window5),gridsize=15,mincnt=5,cmap='viridis')
  p[j].set(xlabel='Entropy' if j==2 else 'Within-site Jacobian norm',ylabel='log10 window MSE')
 order=['M07','M11','M04','M06'];p[4].bar(['Att. diff','Sens. diff','Score var','FullVar'],h.loc[order].auc,color=colors);p[4].set(ylim=(.7,.88),ylabel='AUROC')
 for m,c in zip(['M07','M11','M06'],colors):
  q=d[(d.method==m)&(d.design=='random')];p[5].plot(q.k,q.flip*100,'.-',label=m,color=c)
 p[5].legend();p[5].set(xlabel='Frames per site',ylabel='Flip rate (%)')
 for j,title in enumerate(['Acquisition schematic','Equal attention, different sensitivity','Attention concentration','Decision sensitivity','Constraint targets','Random sampling']):
  p[j].set_title('('+chr(97+j)+') '+title,loc='left')
 fig.suptitle('From Attention Concentration to Decision Sensitivity',fontsize=14)
 save('Figure1_Motivation')
 fig,ax=plt.subplots(figsize=(10,2.7));ax.axis('off')
 for x,y,text in [(.1,.72,'12 × 10 scans\nFrozen embeddings'),(.36,.72,'Shared projection\nAttention and score'),(.62,.72,'Global softmax\nWeighted OCT score'),(.89,.72,'Clinical prior + OCT\nPatient logit'),(.36,.17,'Sensitivity\nw × (v − z)'),(.62,.17,'Within-site variance\nor adjacent differences'),(.89,.17,'BCE + regularizer\nTraining only')]:
  ax.text(x,y,text,va='center',ha='center',bbox=dict(boxstyle='round,pad=.65',facecolor='#e6f3f1',edgecolor=colors[0]))
 for x,y,u,v in [(.2,.72,.255,.72),(.46,.72,.51,.72),(.73,.72,.78,.72),(.36,.58,.36,.31),(.62,.58,.4,.31),(.45,.17,.5,.17),(.74,.17,.78,.17),(.89,.58,.89,.31)]:
  ax.annotate('',(u,v),(x,y),arrowprops=dict(arrowstyle='->',color='#154674'))
 save('Figure2_Architecture')
 f=read('denominator_amplification');fig,ax=plt.subplots(1,2,figsize=(8,3))
 for m,c in zip(['ABMIL','entropy','fullvar'],colors):
  q=f[(f.method==m)&(f.k<10)]
  ax[0].plot(q.k,q.amp,'.-',label=m,color=c);ax[1].plot(q.k,q.tightness,'.-',color=c)
 ax[0].legend();ax[0].set_ylabel('MSE / sampled numerator moment');ax[1].set_ylabel('Analytic upper bound / MSE');ax[1].set_yscale('log')
 for a in ax:a.set_xlabel('Frames per site')
 save('Figure3_Theoretical_Validation')
 fig,ax=plt.subplots(figsize=(8,3))
 for prefix,c,label in [('M',colors[0],'Fixed'),('B',colors[1],'Gradient matched')]:
  ax.plot(range(2,12),h.loc[[prefix+str(i).zfill(2) for i in range(2,12)]].auc,'.-',color=c,label=label)
 ax.set(xticks=range(2,12),xlabel='Constraint ID',ylabel='AUROC');ax.legend();save('Figure4_Ablation')
 fig,ax=plt.subplots(2,3,figsize=(10,5),sharex=True)
 for a,kind in zip(ax.flat,d.design.unique()):
  for m,c in zip(['M06','M11','M19','D10'],colors):
   q=d[(d.method==m)&(d.design==kind)];a.plot(q.k,q.extra_nll,'.-',label=m,color=c)
  a.set_title(kind);a.set_xlabel('Frames per site');a.set_ylabel('Excess NLL')
 ax.flat[0].legend();save('Figure5_Sampling_Robustness')
 g=read('backbone_comparison');g=g[g['mode']=='all'].pivot(index='tag',columns='method',values='auc')
 fig,ax=plt.subplots(figsize=(8,4))
 for m,c in zip(['X06','X11','X07','X19'],colors):ax.plot(g[m],g.index,'o',label=m,color=c)
 ax.set_xlabel('Center-equal AUROC');ax.legend(ncol=4);save('Figure6_Backbone_Generalization')
if __name__=='__main__':run()
