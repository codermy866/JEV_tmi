"""Supplementary paired inference, aggregate-only plots and manifest checks."""
from sampling_stats import *
import torch as t
from sampling_operator import SamplingHead
import matplotlib as mpl
mpl.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.patches import FancyBboxPatch
mpl.rcParams.update({'svg.fonttype':'none','axes.spines.top':False,'axes.spines.right':False,'axes.grid':True,'grid.alpha':.18,'font.size':10,'svg.hashsalt':'sampling'})
def save(name):
 plt.tight_layout()
 for fmt in ['svg','pdf']:plt.savefig(out/(name+'.'+fmt),bbox_inches='tight',metadata={'Creator':'JEV-TMI'})
 plt.close()
def csv(n):return pd.read_csv(out/(n+'.csv'))
def read(m):
 z=np.empty((3,984));o=z.copy();att=[]
 for r,seed in enumerate([17,29,43]):
  for c in b.centers:
   f,=Path('private/mil').rglob(f'projectedA_all_{c}_{seed}_{m}.npz')
   with np.load(f) as d:
    i=d['ids'];z[r,i]=d['z'];o[r,i]=d['off']
    a=t.tensor(d['a']);v=t.tensor(d['v'])
    w=SamplingHead(m).pool(a,v,True)[1] if m.startswith('kl') else a.flatten(1).softmax(1)
    att.append(w.flatten(1).sort(descending=True).values.numpy())
 return z,o,np.concatenate(att).mean(0)
ms=['ABMIL','fullvar','si_fullvar','kl_spatial','kl_spatial_si']
labels=['ABMIL','FullVar','SI','KL spatial','KL + SI']
colors=['#506175','#00766b','#c35525','#5b57ac','#b48212']
def main():
 a=csv('amplitude_matched')
 assert len(a)==75 and len(csv('training_manifest'))==3480
 add=[]
 for root in [*Path('private').glob('sf_inner*'),Path('private/amplitude')]:
  for f in root.rglob('*.npz'):
   tag,c,seed,m=f.stem.split('_',3)
   group=tag[5:] if tag.startswith('inner') else c
   with np.load(f) as d:
    assert np.array_equal(d['ids'],np.where(b.groups==group)[0]) and np.isfinite(d['z']).all()
    add.append(dict(tag='projectedA',mode='all',center=c,seed=int(seed),method=m,n=len(d['ids']),version=str(d['version']),stage='inner' if group!=c else 'amplitude',held=group))
 assert len(add)==415
 x=pd.concat([csv('training_manifest').assign(stage='outer'),pd.DataFrame(add)])
 assert not x.duplicated(['stage','tag','mode','method','seed','center','held']).any()
 x.to_csv(out/'all_fits.csv',index=False)
 gpu=pd.read_csv('private/logs/gpu_timeline.csv')
 gpu.drop(columns=['pid','job','error','remaining','eta_min','finished']).to_csv(out/'gpu_timeline.csv',index=False)
 z={};o={};att={};matched={}
 for m in ms:
  z[m],o[m],att[m]=read(m)
  matched[m]=z[m].copy()
  for q in a[a.method==m].itertuples():
   idx=([17,29,43].index(q.seed),b.groups==q.center)
   matched[m][idx]=o[m][idx]+q.scale*(z[m][idx]-o[m][idx])
 rows=[];forest=[]
 for m in ms:
  if m=='fullvar':continue
  for metric in ['auc','nll','brier']:
   if metric=='auc':
    draws=boot(matched[m])-boot(z['fullvar'])
    mean=a[a.method==m].auc.mean()-a[a.method=='fullvar'].auc.mean()
   else:
    loss=lambda v:np.logaddexp(0,(1-2*Y)*v) if metric=='nll' else (expit(v)-Y)**2
    diff=(loss(matched[m])-loss(z['fullvar'])).mean(0)
    draws=sum(w@diff[b.groups==c]/w.shape[1] for c,w in W.items())/5
    mean=np.mean([diff[b.groups==c].mean() for c in W])
   rows.append(dict(method=m,metric=metric,delta=mean,**interval(draws)))
 adjust(pd.DataFrame(rows)).to_csv(out/'amplitude_pairs.csv',index=False)
 extra=[]
 for m,ref in [('si_fullvar','ABMIL'),('kl_spatial_si','ABMIL'),('kl_spatial_si','si_fullvar')]:
  for metric in ['auc','brier','nll']:
   if metric=='auc':
    draws=boot(matched[m])-boot(matched[ref])
    mean=a[a.method==m].auc.mean()-a[a.method==ref].auc.mean()
   else:
    loss=lambda v:np.logaddexp(0,(1-2*Y)*v) if metric=='nll' else (expit(v)-Y)**2
    diff=(loss(matched[m])-loss(matched[ref])).mean(0)
    draws=sum(w@diff[b.groups==c]/w.shape[1] for c,w in W.items())/5
    mean=np.mean([diff[b.groups==c].mean() for c in W])
   extra.append(dict(method=m,ref=ref,metric=metric,delta=mean,**interval(draws)))
 adjust(pd.DataFrame(extra)).to_csv(out/'amplitude_controls.csv',index=False)
 for c,w in W.items():
  i=b.groups==c;p=Y[i]==1
  def draw(v):
   q=v[:,i];d=q[:,p,None]-q[:,None,~p]
   h=((d>0)+.5*(d==0)).mean(0)
   return ((w[:,p]@h)*w[:,~p]).sum(1)/h.size,h.mean()
  l,s=draw(z['kl_spatial_si']);r,u=draw(z['fullvar'])
  forest.append(dict(center=c,delta=s-u,**interval(l-r)))
 f=pd.DataFrame(forest)
 adjust(f).to_csv(out/'center_pairs.csv',index=False)
 plt.figure(figsize=(7,3))
 plt.errorbar(f.delta,f.center,xerr=[f.delta-f.low,f.high-f.delta],fmt='o',color=colors[1],capsize=3);plt.axvline(0,color='k',ls=':');plt.xlabel('AUROC difference, KL + SI minus FullVar (95% CI)');save('forest')
 h=csv('summary');h=h[h['mode']=='all'].set_index('method').loc[ms]
 plt.figure(figsize=(7,3));plt.barh(labels,h.auc,color=colors,xerr=[h.auc-h.low,h.high-h.auc],capsize=3);plt.xlim(.69,.91);plt.xlabel('Center-equal AUROC (95% CI)');save('ablation')
 g=csv('sampling_budget');g=g[(g['mode']=='all')&(g.strategy=='random')]
 fig,ax=plt.subplots(1,2,figsize=(10,3.6))
 for m,l,col in zip(ms,labels,colors):
  d=g[g.method==m].sort_values('k')
  for panel,metric in zip(ax,['auc','degradation']):
   panel.plot(d.k,d[metric],'.-',color=col,label=l);panel.set_xlabel('Frames per site');panel.set_ylabel(metric)
 ax[1].legend(fontsize=8);save('budget')
 plt.figure(figsize=(7,3))
 for m,l,col in zip(ms,labels,colors):plt.plot(np.arange(1,121),att[m],color=col,label=l)
 plt.xlabel('Within-patient attention rank');plt.ylabel('Mean weight');plt.yscale('log');plt.legend();save('attention')
 d=csv('backbone_effects');d=d[d['mode']=='all'].pivot(index='tag',columns='method',values='delta_auc')[ms]
 d.agg(['mean','median']).to_csv(out/'cross_summary.csv')
 fig,ax=plt.subplots(figsize=(7,4));im=ax.imshow(d,cmap='RdBu',vmin=-.08,vmax=.08,aspect='auto')
 ax.set_xticks(range(5),labels);ax.set_yticks(range(len(d)),d.index)
 for i,row in enumerate(d.values):
  for j,v in enumerate(row):ax.text(j,i,f'{v:+.3f}',ha='center',va='center',color='white' if abs(v)>.045 else 'black')
 ax.set_title('AUROC difference from matched FullVar');save('backbone_interaction')
 fig,ax=plt.subplots(figsize=(12,3.4));ax.axis('off')
 for i,(x,y,label) in enumerate([(0,.62,'12 sites × 10 frames\nFrozen OCT features'),(.25,.62,'256-D projection\nScores a and values v'),(.5,.62,'Softmax or KL pool\nOCT score z = wᵀv'),(.75,.62,'Prior + z\nPatient probability'),(.25,.05,'Source-fitted prior\nClinical + colposcopy'),(.5,.05,'Training penalty\nFullVar or SI or none'),(.75,.05,'Training objective\nBCE + penalty')]):
  ax.add_patch(FancyBboxPatch((x+.01,y),.20,.29,boxstyle='round,pad=.01',fc=['#edf3fc','#e1f4f1'][i%2],ec='#246474'));ax.text(x+.11,y+.145,label,ha='center',va='center')
 for start,end in [((.22,.76),(.25,.76)),((.47,.76),(.5,.76)),((.72,.76),(.75,.76)),((.61,.61),(.61,.35)),((.72,.19),(.75,.19)),((.86,.61),(.86,.35)),((.36,.35),(.36,.48)),((.36,.48),(.78,.48)),((.78,.48),(.78,.61))]:
  ax.annotate('',xy=end,xytext=start,arrowprops=dict(arrowstyle='->',color='#35516c'))
 save('architecture')
if __name__=='__main__':main()
