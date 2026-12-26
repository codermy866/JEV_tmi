from decision_data import *
from sampling_stats import W
from scipy.stats import rankdata
def run():
 rows=[]
 for m in ['ABMIL','fullvar','entropy','smooth','stable','global_matched','random_fullvar','l2']:
  a=pd.read_pickle('private/'+m+'.pkl')
  for target in ['random5','window5','shift3','random8']:
   for feat in ['entropy','local_g']:
    x=rankdata(a[feat])/984;y=rankdata(a[target])/984
    mat=np.stack([x,y,x*x,y*y,x*y],1)
    u,v,p,q,r=(sum(w@mat[b.groups==c] for c,w in W.items())/984).T
    rho=(r-u*v)/np.sqrt((p-u*u)*(q-v*v))
    rows.append(dict(method=m,target=target,feature=feat,rank_correlation=np.corrcoef(x,y)[0,1],low=np.quantile(rho,.025),high=np.quantile(rho,.975)))
 pd.DataFrame(rows).to_csv(out/'attention_sensitivity_correlation.csv',index=False)
 d=pd.read_csv(out/'cross_fitted_regression.csv').pivot(index=['method','target'],columns='model',values='r2')
 d['R2_minus_R1']=d.R2-d.R1;d.to_csv(out/'sensitivity_prediction.csv')
if __name__=='__main__':run()
