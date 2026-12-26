from decision_data import *
from itertools import combinations
def checks():
 rows=[]
 for kind in ['uniform','sharp','observed']:
  a=t.randn(3,12,10,dtype=t.double)
  if kind=='uniform':a.zero_()
  if kind=='sharp':a[:,0,1]=13
  a.requires_grad_();v=t.randn_like(a)
  if kind=='observed':
   W,V,*_=load('fullvar',17);a=t.tensor(np.log(W[:3]),requires_grad=True);v=t.tensor(V[:3])
  def fn(a):return (a.flatten(1).softmax(1)*v.flatten(1)).sum()
  w=a.flatten(1).softmax(1).view_as(a)
  z=(w*v).sum((1,2),keepdim=True);g=w*(v-z)
  grad=t.autograd.grad(fn(a),a)[0]
  e=t.zeros_like(a);e[0,1,2]=1e-5
  q=120*g;i,j=t.triu_indices(10,10,1);dx=q[:,:,i]-q[:,:,j]
  row=dict(case=kind,autograd=float(abs(g-grad).max()),fd=float(abs((fn(a+e)-fn(a-e))/2e-5-g[0,1,2])),pair=float(abs(dx.square().sum(-1)/100-q.var(-1,unbiased=False)).max()),delete=float(abs(((w*v).sum((1,2),keepdim=True)-w*v)/(1-w)-z+g/(1-w)).max()),tau_limit=float((1-2/(t.sqrt(1+(dx/1e7)**2)+1)).abs().max()))
  assert max(list(row.values())[1:])<1e-7
  rows.append(row)
 pd.DataFrame(rows).to_csv(out/'gradient_validation.csv',index=False)
def run():
 t.manual_seed(11);checks()
 records=[];den=[]
 for method in ['ABMIL','fullvar','stable','entropy','smooth','global_matched','random_fullvar','uniform_reg']:
  for seed in (17,29,43):
   w,v,r,o=load(method,seed)
   g=w*(v-r[:,None,None]);R=(120*g).var(-1).mean(1)
   for k in [1,2,3,4,5,6,8,9,10]:
    p=k/10
    masks=np.eye(10)[list(combinations(range(10),k))].sum(1)
    theory=(10-k)/(108*k)*R
    exact=(g@masks.T/p).var(-1).sum(1)
    low=np.sort(w,axis=-1)[:,:,:k].sum((1,2))/p
    assert np.max(abs(theory-exact))<1e-10
    vals=[]
    for j in range(2 if k==5 else 1):
     M=globals()['masks'](k,'random',512 if k==5 else 128).flatten(2)
     if j:M=M.roll(173,1)
     h=t.tensor(np.stack([w,w*v,g],-1).reshape(984,120,3),device='cuda')
     vals.append((M.transpose(0,1).bmm(h).transpose(0,1)/p).cpu().numpy())
    d,x,A=np.concatenate(vals).transpose(2,0,1)
    B=d-1
    err=abs(x/d-r-A/d)
    assert np.max(err)<1e-9 and (d>=low-1e-10).all()
    U=A*A;T=U/d**2
    records.append(dict(method=method,seed=seed,k=k,identity_error=err.max(),enum_error=abs(theory-exact).max(),analytic=theory.mean(),enumeration=exact.mean(),mc=U.mean(),mse=T.mean(),min_slack=(d-low).min()))
    for c in b.centers:
     i=b.groups==c;u=U[:,i];b1=B[:,i];t1=T[:,i].mean(0);bound=theory[i]/low[i]**2
     den.append(dict(method=method,seed=seed,k=k,center=c,mean_B=b1.mean(),var_B=b1.var(0).mean(),min_mass=1+b1.min(),p05=1+np.quantile(b1,.05),cov_AB=(A[:,i]*b1).mean(),a2b=(u*b1).mean(),a2b2=(u*b1*b1).mean(),approx=(u*(1-2*b1+3*b1**2)).mean(),mse=t1.mean(),amp=t1.mean()/u.mean() if k<10 else 1,lower=low[i].mean(),upper=bound.mean(),tightness=bound.mean()/t1.mean() if k<10 else np.nan,relative_error=abs(theory[i].mean()-t1.mean())/t1.mean() if k<10 else np.nan))
  print(method,flush=True)
 pd.DataFrame(records).to_csv(out/'finite_sampling_identity.csv',index=False)
 pd.DataFrame(den).to_csv(out/'denominator_analysis.csv',index=False)
if __name__=='__main__':run()
