from decision_data import *
from sampling_stats import W,interval,adjust,Y
from scipy.stats import rankdata
from collections import defaultdict
dest=Path('private/budget')
dest.mkdir(exist_ok=True)
def read(m,mode,seed):
 a,v=np.empty((2,984,12,10))
 off,z,scale=np.empty((3,984))
 for c in b.centers:
  def file(method):
   tag='scale' if method.startswith('M') else 'projectedA'
   return Path('private/ds')/f'{tag}_{mode}_{c}_{seed}_{method}.npz'
  with np.load(file(m)) as d,np.load(file('M06')) as f:
   i=d['ids'];a[i]=d['a'];v[i]=d['v'];off[i]=d['off'];z[i]=d['z'];scale[i]=float(f['sd'])/float(d['sd'])
 w=softmax(a.reshape(984,-1),axis=1).reshape(a.shape)
 if m=='M16':w.fill(1/120)
 np.testing.assert_allclose((w*v).sum((1,2))+off,z,atol=3e-5,rtol=1e-5)
 return w,v,off,z-off,scale
def calc(methods,mode):
 data=[read(m,mode,s) for m in methods for s in [17,29,43]]
 w,v,o,r,kappa=map(np.stack,zip(*data))
 h=t.tensor(np.stack([w,w*v],-1).reshape(len(w),984,120,2).transpose(1,2,0,3).copy().reshape(984,120,-1),device='cuda')
 for k in [10,9,8,6,5,4,3,2,1]:
  for kind in ['random','even','parity','window','gap','shift']:
   name=dest/f'{mode}_{k}_{kind}.csv'
   if name.exists():continue
   mask=masks(k,kind,100 if k!=10 else 1).flatten(2)
   q=mask.transpose(0,1).bmm(h).reshape(984,len(mask),len(w),2)
   obs=(q[...,1]/q[...,0]).permute(2,1,0).cpu().numpy()
   rec=[];samples={}
   for l,m in enumerate(methods):
    sl=slice(3*l,3*l+3)
    for match in [0,1]:
     factor=kappa[sl,None,:] if match else 1.
     z=obs[sl]*factor+o[sl,None,:];f=r[sl,None,:]*factor+o[sl,None,:]
     if k==10:z=f
     loss=lambda a:np.logaddexp(0,(1-2*Y)*a)
     diff=loss(z)-loss(f)
     samples[m+str(match)]=diff.mean((0,1))
     for c in b.centers:
      i=b.groups==c;y=Y[i]
      u=z[:,:,i];base=f[:,:,i]
      def auc(x):return ((rankdata(x,axis=2)*y).sum(2)-sum(y)*(sum(y)+1)/2).mean()/(sum(y)*sum(1-y))
      def ece(x):
       p=expit(x);bins=np.minimum(9,(p*10).astype(int))
       return sum(abs(((p-y)*(bins==b)).sum(2)) for b in range(10)).mean()/len(y)
      rec.append(dict(method=m,mode=mode,matched=match,k=k,design=kind,center=c,auc=auc(u),full_auc=auc(base),nll=loss(z)[:,:,i].mean(),full_nll=loss(f)[:,:,i].mean(),extra_nll=diff[:,:,i].mean(),mse=((u-base)**2).mean(),flip=((u>=0)!=(base>=0)).mean(),prob_change=abs(expit(u)-expit(base)).mean(),delta_ece=ece(u)-ece(base)))
   if k==5 and kind=='random':np.savez(dest/f'{mode}.npz',**samples)
   pd.DataFrame(rec).to_csv(name,index=False)
   print(name,flush=True)
if __name__=='__main__':
 methods=['M06','M19','M11','M13','M15','M16','D10','D09','M07','B06','B11','B07']
 for mode in ['all','oct']:calc(methods,mode)
 d=pd.concat(pd.read_csv(f) for f in dest.glob('*.csv'))
 h=d.groupby(['mode','method','matched','design','k']).mean(numeric_only=True).reset_index()
 h.to_csv(out/'sampling_budget.csv',index=False)
 rows=[]
 for key,g in h.groupby(['mode','method','matched','design']):
  mode,m,match,design=key
  row=dict(mode=mode,method=m,matched=match,design=design,worst_auc=g.auc.min(),worst_nll=g.nll.max(),area=np.trapz(g.auc,g.k)/9)
  if design=='random' and m!='M06':
   with np.load(dest/f'{mode}.npz') as a:
    diff=a['M06'+str(match)]-a[m+str(match)]
   draw=sum(w@diff[b.groups==c]/w.shape[1] for c,w in W.items())/5
   row.update(improvement=np.mean([diff[b.groups==c].mean() for c in W]),**interval(draw))
  rows.append(row)
 a=pd.DataFrame(rows);pd.concat([adjust(a.dropna()),a[a.p.isna()]]).to_csv(out/'sampling_stability.csv',index=False)
