from decision_data import *
from scipy.stats import spearmanr
from decision_stats import pred
from sampling_stats import W,interval,adjust
from native_stats import scalar
def run():
 den=pd.read_csv(out/'denominator_analysis.csv')
 den.groupby(['method','k']).mean(numeric_only=True).to_csv(out/'denominator_amplification.csv')
 den[['method','seed','center','k','lower','upper','tightness','relative_error']].to_csv(out/'theoretical_bound_tightness.csv',index=False)
 frames=[];validation=[];review=[]
 for m in ['ABMIL','entropy','smooth','stable','fullvar','global_matched','random_fullvar','uniform_reg']:
  for seed in [17,29,43]:
   w,v,r,o=load(m,seed)
   z,d=sample(w,v,5,'random',256)
   g=w*(v-r[:,None,None]);J=np.sqrt((g**2).sum((1,2)))
   lb=2*np.sort(w)[:,:,:5].sum((1,2))
   A=(z-r)*d
   bce=np.logaddexp(0,(r+o)*(1-2*b.y))
   upper=1200*g.var(-1).sum(1)/108/lb**2
   error=((z-r)**2).mean(0)
   if m!='uniform_reg':
    frames.append(dict(method=m,seed=seed,denominator_vs_jac=spearmanr(d.var(0),J).statistic,denominator_vs_bce=spearmanr(d.var(0),bce).statistic,bound_vs_bce=spearmanr(upper,bce).statistic,tightness_max=np.max(upper/np.maximum(error,1e-20)),lower_p05=np.quantile(lb,.05),lower_p95=np.quantile(lb,.95)))
   if m=='fullvar':
    for site in range(12):
     review.append(dict(site=site+1,seed=seed,sensitivity=np.linalg.norm(g[:,site],axis=1).mean(),mean_abs_deletion=np.mean(abs(g[:,site]/(1-w[:,site])))))
 pd.DataFrame(frames).to_csv(out/'mass_correlations.csv',index=False)
 pd.DataFrame(review).to_csv(out/'site_distribution.csv',index=False)
 for tag in ['projectedA','towerA','mirageB','visionfmB','bare','jev','dinov2B','convnext_tinyA','vit_b_16A','resnet50A']:
  for seed in (17,29,43):
   w,v,r,o=load('M06' if tag=='projectedA' else 'X06',seed,tag=tag if tag!='projectedA' else 'scale')
   g=w*(v-r[:,None,None])
   for k in [1,5,9,10]:
    from itertools import combinations
    masks=np.eye(10)[list(combinations(range(10),k))].sum(1)
    eta=(10-k)/(108*k)*(120*g).var(-1).mean(1)
    ex=(g@masks.T*(10/k)).var(-1).sum(1)
    err=np.max(abs(eta-ex));assert err<1e-9
    validation.append(dict(tag=tag,seed=seed,k=k,error=err))
 pd.DataFrame(validation).to_csv(out/'numerical_validation.csv',index=False)
 rows=[]
 for m,ref in [('M11','M07'),('B11','B07'),('M06','M16'),('M06','M13'),('M06','M15'),('D10','M06')]:
  loss=lambda z:np.logaddexp(0,(1-2*b.y)*z).mean(0)
  d=loss(pred(m))-loss(pred(ref))
  vals=sum(w@d[b.groups==c]/w.shape[1] for c,w in W.items())/5
  rows.append(dict(method=m,ref=ref,delta=np.mean([d[b.groups==c].mean() for c in W]),**interval(vals)))
 adjust(pd.DataFrame(rows)).to_csv(out/'paired_nll.csv',index=False)
 oldamp=pd.read_csv('results/sampling_final/amplitude_matched.csv')
 oldamp[oldamp.method=='ABMIL'].to_csv(out/'M18.csv',index=False)
if __name__=='__main__':run()
