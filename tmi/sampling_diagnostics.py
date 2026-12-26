from sampling_masks import *
from sampling_stats import W,interval,adjust
def diagnose():
 rows=[];scales=[]
 for f in Path('private/mil').rglob('projectedA_all_*.npz'):
  _,_,c,seed,m=f.stem.split('_',4)
  with np.load(f) as d:
   if 'a' not in d:continue
   a=t.tensor(d['a'],requires_grad=True);v=t.tensor(d['v'])
   z=model(m,a,v)
   if m.startswith('kl'):_,w,gap=SamplingHead(m).pool(a,v,True)
   elif m.startswith('uniform'):w=t.ones_like(a)/120
   elif m=='exact':w=a.softmax(-1)/12
   else:w=(a/(2 if m=='temp' else 1)).flatten(1).softmax(1).view_as(a)
   g=t.autograd.grad(z.sum(),a)[0] if z.requires_grad else t.zeros_like(a)
   local=g-g.mean(-1,keepdim=True)
   def norm(x):return x.flatten(1).norm(dim=1).mean().item()
   entropy=-(w*w.clamp_min(1e-20).log()).sum((1,2))
   y=b.y[d['ids']]==1
   rows.append(dict(method=m,center=c,seed=seed,oct_sd=z.std().item(),abs_oct=z.abs().mean().item(),jac=norm(g),within=norm(local),between=norm(g-local),effective=entropy.exp().mean().item(),entropy=entropy.mean().item(),maximum=w.flatten(1).max(1).values.mean().item(),gradient=float(d['grad']),positive=z[y].mean().item(),negative=z[~y].mean().item(),weight_l1=(w-a.flatten(1).softmax(1).view_as(a)).abs().sum((1,2)).mean().item(),gap=gap.mean().item() if m.startswith('kl') else 0))
   if m in ['si_fullvar','kl_spatial_si']:
    from sampling_operator import sensitivity_ratio
    for scale in [.01,.1,1,10,100]:
     h=t.autograd.grad(model(m,a,v*scale).sum(),a)[0]
     scales.append(dict(method=m,scale=scale,max_diff=(sensitivity_ratio(g)-sensitivity_ratio(h)).abs().max().item()))
 pd.DataFrame(rows).to_csv(out/'gradient_audit.csv',index=False)
 pd.DataFrame(scales).groupby(['method','scale']).max().to_csv(out/'scale_invariance.csv')
def budgets():
 x=pd.concat([pd.read_csv(f) for f in Path('private/budgets').glob('*.csv')])
 h=x.groupby(['mode','method','strategy','k']).mean(numeric_only=True).drop(columns='seed')
 h.to_csv(out/'sampling_budget.csv')
 rows=[]
 for (mode,m,strategy),g in h.reset_index().groupby(['mode','method','strategy']):
  rows.append(dict(mode=mode,method=m,strategy=strategy,worst_nll=g.nll.max(),auc_area=np.trapz(g.auc,g.k)/9))
 pd.DataFrame(rows).to_csv(out/'budget_area.csv',index=False)
 def load(m):return np.load('private/budgets/all_'+m+'.npy').mean(0)
 rows=[]
 for m in h.loc['all'].index.get_level_values(0).unique():
  diff=load('fullvar')-load(m)
  if m=='fullvar':continue
  draws=sum(w@diff[b.groups==c]/w.shape[1] for c,w in W.items())/5
  rows.append(dict(method=m,improvement=sum(diff[b.groups==c].mean() for c in W)/5,**interval(draws)))
 adjust(pd.DataFrame(rows)).to_csv(out/'sampling_degradation.csv',index=False)
if __name__=='__main__':diagnose();budgets()
