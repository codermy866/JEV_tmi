from center_fit import arms,seeds
from decision_data import *
from sampling_stats import W,Y,interval,adjust,boot,scalar
from scipy.stats import rankdata
out=Path('results/centering')
root=Path('private/ds')
def macro(x):
 return np.mean([x[...,b.groups==c].mean() for c in b.centers])
def loss(x):return np.logaddexp(0,(1-2*Y)*x)
def draw(x):
 return sum(w@x[...,b.groups==c].reshape(-1,w.shape[1]).mean(0)/w.shape[1] for c,w in W.items())/5
def read(fam,arm,mode):
 shape=(3,984)
 a,v=np.empty((2,*shape,12,10));o,r,sd=np.empty((3,*shape));runs=[]
 for j,s in enumerate(seeds):
  for c in b.centers:
   pre=f'projectedA_{mode}_{c}_{s}_'
   with np.load(root/(pre+fam+'-'+arm+'.npz')) as f:
    i=f['ids']
    assert np.array_equal(i,np.flatnonzero(b.groups==c))
    a[j,i]=f['a'];v[j,i]=f['v'];o[j,i]=f['off'];r[j,i]=f['z']-f['off'];sd[j,i]=f['sd']
    err=np.nan
    if arm in ['zero','exact']:
     name={('V','zero'):'M05',('V','exact'):'fullvar',('A','zero'):'M10',('A','exact'):'stable'}[fam,arm]
     file=Path('private/previous' if name.startswith('M') else 'private/history/mil')/(pre+name+'.npz')
     with np.load(file) as old:
      assert np.array_equal(old['ids'],i)
      if not name.startswith('M'):assert str(old['version'])==versions['projectedA',mode,c,s,name]
      else:assert str(old['version'])==previous.loc[mode,c,s,name]
      err=abs(old['z']-f['z']).max()
    runs.append(dict(family=fam,arm=arm,mode=mode,center=c,seed=s,n=len(i),max_replay_error=err,version=str(f['version']),train_seconds=float(f['train']),peak_mb=float(f['mem']),initial_ratio=f['stats'][3],last_ratio=f['stats'][7],source_sd=float(f['sd'])))
 w=softmax(a.reshape(3,984,120),axis=2).reshape(a.shape)
 z=(w*v).sum((2,3));np.testing.assert_allclose(z,r,atol=5e-5,rtol=1e-5)
 assert np.isfinite(z).all() and sd.min()>0
 return w,v,o,z,sd,runs
def main():
 global previous
 his=pd.read_csv('results/decision_sensitivity/training_manifest.csv')
 previous=his[his.tag=='projectedA'].set_index(['mode','outer','seed','method']).version
 fits=[];cent=[];summary=[];bud=[];test=[];gauge=[];mechanism=[]
 for mode in ['all','oct']:
  ref=read('V','exact',mode)[4]
  for fam in ['V','A']:
   blocks={}
   for arm in arms:
    w,v,o,z,sd,runs=read(fam,arm,mode)
    fits+=runs
    if arm in ['zero','exact']:
     def penalty(v,z):
      center=z if arm=='exact' else z*0
      q=w*120*(v-center[...,None,None])
      return q.var(-1).mean(-1) if fam=='V' else (np.diff(q,axis=-1)**2).mean((2,3))
     base=penalty(v,z)
     for shift in [-2,-1,1,2]:
      r=((v+shift)*w).sum((2,3))
      gauge.append(dict(mode=mode,family=fam,arm=arm,shift=shift,logit_error=abs((r+o-shift)-(z+o)).max(),mean_absolute_penalty_change=macro(abs(penalty(v+shift,r)-base)),max_penalty_change=abs(penalty(v+shift,r)-base).max()))
    hz=t.tensor(np.stack([w,w*v],-1).transpose(1,2,3,0,4).reshape(984,120,6),device='cuda')
    samples={}
    for design,k in [('random',5),('window',5),('shift',3),('random',8),('random',2)]:
     mat=masks(k,design,100).flatten(2).transpose(0,1)
     d,tv=mat.bmm(hz).reshape(984,100,3,2).permute(3,2,1,0).cpu().numpy()
     obs=tv/d
     samples[design+str(k)]=obs
     if arm in ['zero','exact']:
      pred0=tv/(k/10)-z[:,None]
      pred1=(tv-d*z[:,None])/(k/10)
      actual=obs-z[:,None]
      for name,p in [('uncentered',pred0),('centered',pred1)]:
       mechanism.append(dict(mode=mode,family=fam,arm=arm,design=design,k=k,predictor=name,residual_mse=macro((actual-p)**2),observed_mse=macro(actual**2),explained=1-macro((actual-p)**2)/macro(actual**2)))
    for matched in [0,1]:
     scale=ref/sd if matched else np.ones_like(z)
     full=o+scale*z
     per=[]
     for c in b.centers:
      i=b.groups==c
      vals=pd.DataFrame([scalar(Y[i],x[i]) for x in full]).mean()
      cent.append(dict(mode=mode,family=fam,arm=arm,matched=matched,center=c,**vals))
      per.append(vals)
     a=pd.DataFrame(per)
     metrics=dict(mode=mode,family=fam,arm=arm,matched=matched)
     summary.append(dict(**metrics,**a.mean(),worst_auc=a.auc.min(),oct_sd=np.mean([(scale*z)[:,b.groups==c].std(1).mean() for c in b.centers])))
     record=dict(auc=full,nll=loss(full))
     for key,x in samples.items():
      sub=o[:,None]+scale[:,None]*x
      diff=sub-full[:,None];mse=(diff**2).mean(1);extra=loss(sub).mean(1)-loss(full)
      auc=[]
      for c in b.centers:
       i=b.groups==c;y=Y[i];n=y.sum()
       auc.append(((rankdata(sub[:,:,i],axis=2)*y).sum(-1)-n*(n+1)/2).mean()/(n*(len(y)-n)))
      bud.append(dict(**metrics,protocol=key,auc=np.mean(auc),extra_nll=macro(extra),mse=macro(mse),flip=macro((sub>=0)!=(full[:,None]>=0)),prob_change=macro(abs(expit(sub)-expit(full[:,None])))))
      if key=='random5':record.update(extra_nll=extra,mse=mse)
     blocks[arm,matched]=record
    print(mode,fam,arm,flush=True)
   for matched in [0,1]:
    for arm in ['zero','mean','stop','half','over']:
     for metric in ['auc','nll','extra_nll','mse']:
      a=blocks['exact',matched][metric];d=blocks[arm,matched][metric]
      if metric=='auc':
       def score(x):return np.mean([scalar(Y[b.groups==c],v[b.groups==c])['auc'] for c in b.centers for v in x])
       delta=score(a)-score(d);dist=boot(a)-boot(d)
      else:delta=macro(a-d);dist=draw(a-d)
      group='primary' if mode=='all' and arm=='zero' and not matched else 'secondary'
      test.append(dict(group=group,mode=mode,family=fam,matched=matched,ref=arm,metric=metric,delta=delta,**interval(dist)))
 for name,rows in [('summary',summary),('centers',cent),('sampling',bud),('invariance',gauge),('mechanism',mechanism),('manifest',fits)]:
  pd.DataFrame(rows).to_csv(out/(name+'.csv'),index=False)
 df=pd.DataFrame(test)
 pd.concat([adjust(g) for _,g in df.groupby('group')]).to_csv(out/'paired.csv',index=False)
if __name__=='__main__':main()
