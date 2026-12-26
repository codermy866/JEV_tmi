from decision_data import *
from scipy.stats import spearmanr
from sklearn.pipeline import make_pipeline
from sklearn.linear_model import Ridge
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import r2_score
def run():
 rows=[]
 for m in ['ABMIL','fullvar','stable','smooth','entropy','global_matched','random_fullvar','l2']:
  a=pd.read_pickle(f'private/{m}.pkl')
  extra=[]
  for seed in [17,29,43]:
   w,v,r,o=load(m,seed)
   def feats(h):
    norm=lambda x:np.linalg.norm(x.reshape(984,-1),axis=1)
    u=h-h.mean(-1,keepdims=True)
    return np.stack([norm(h),norm(u),norm(h-u),abs(h).max((1,2)),norm(np.diff(h)),h.var((1,2)),norm(h)/(abs(h).sum((1,2))+1e-15),norm(h.sum(-1))],1)
   extra.append([feats(w),feats(v),feats(w*v),feats(w*(v-r[:,None,None]))])
  for name,h in zip(['weight','value','contribution','sensitivity'],np.mean(extra,0)):
   x=np.column_stack([a.risk,a.amp,h])
   for target in ['random5','random8','window5','shift3']:
    y=a[target].values;pred=np.zeros_like(y)
    for c in b.centers:
     j=b.groups!=c
     pred[~j]=make_pipeline(StandardScaler(),Ridge(alpha=1.)).fit(x[j],y[j]).predict(x[~j])
    rows.append(dict(method=m,object=name,target=target,r2=r2_score(y,pred),mae=abs(pred-y).mean(),spearman=spearmanr(y,pred).statistic))
 pd.DataFrame(rows).to_csv(out/'matched_regressors.csv',index=False)
if __name__=='__main__':run()
