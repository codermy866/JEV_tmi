from decision_data import *
from scipy.stats import spearmanr,rankdata
from sklearn.linear_model import Ridge
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import r2_score
from sklearn.pipeline import make_pipeline
from sklearn.model_selection import StratifiedKFold
def features(w,v,r,o):
 g=w*(v-r[:,None,None]);u=g-g.mean(-1,keepdims=True)
 norm=lambda x:np.linalg.norm(x.reshape(984,-1),axis=1)
 H=-(w*np.log(w)).sum((1,2))
 a=w.reshape(984,-1)
 y=b.y;z=r+o;p=expit(z)
 cols=dict(risk=expit(o),amp=abs(r),entropy=H,maximum=a.max(1),effective=np.exp(H),variance=a.var(1),gini=a.copy().astype(float))
 cols['gini']=(np.sort(a,axis=1)*(2*np.arange(120)-119)).sum(1)/120
 cols.update(local_w=w.var(-1).mean(1),dw=norm(np.diff(w)),global_g=norm(g),local_g=norm(u),between_g=norm(g-u),max_g=abs(g).max((1,2)),dg=norm(np.diff(g)),var_g=g.var((1,2)),concentration=norm(g)/(abs(g).sum((1,2))+1e-15),site_sd=norm(g.sum(-1)))
 cols.update(bce=np.logaddexp(0,z*(1-2*y)),brier=(p-y)**2,abs_error=abs(p-y),correct=(p>=.5)==y,margin=abs(z))
 return pd.DataFrame(cols).astype(float)
def run():
 summary=[];cor=[];reg=[]
 for m in ['ABMIL','fullvar','entropy','smooth','stable','global_matched','random_fullvar','l2']:
  dfs=[]
  for seed in (17,29,43):
   w,v,r,o=load(m,seed)
   df=features(w,v,r,o)
   for kind,k in [('random',5),('window',5),('shift',3),('random',8)]:
    s,_=sample(w,v,k,kind)
    z=s+o;f=r+o
    key=kind+str(k)
    df[key]=((s-r)**2).mean(0)
    df[key+'_nll']=np.logaddexp(0,z*(1-2*b.y)).mean(0)-df.bce
    df[key+'_flip']=((z>=0)!=(f>=0)).mean(0)
    df[key+'_worst']=abs(s-r).max(0)
    df[key+'_prob']=abs(expit(z)-expit(f)).mean(0)
   dfs.append(df)
  d=sum(dfs)/3
  d.to_pickle(f'private/{m}.pkl')
  for c in b.centers:
   summary.append(dict(method=m,center=c,**d[b.groups==c].mean().to_dict()))
  base=list(d)[:2];att=list(d)[2:9];sens=list(d)[9:17]
  for key in ['random5','window5','shift3','random8']:
   y=d[key].values
   for c in ['pooled',*b.centers]:
    i=np.ones(len(y),bool) if c=='pooled' else b.groups==c
    X=np.column_stack([np.ones(sum(i)),d.loc[i,['amp','margin','risk','entropy']],b.y[i],pd.get_dummies(b.groups[i]).values]).astype(float)
    def res(x):return x-X@np.linalg.lstsq(X,x,rcond=None)[0]
    for name in att+sens:
     x=d[name].values[i];targ=y[i]
     cor.append(dict(method=m,center=c,target=key,feature=name,pearson=np.corrcoef(x,targ)[0,1],spearman=spearmanr(x,targ).statistic,partial=np.corrcoef(res(x),res(targ))[0,1] if name!='entropy' else np.nan))
   for j,cols in enumerate([base,base+att,base+sens,base+att+sens]):
    pred=np.zeros_like(y)
    for c in b.centers:
     tr=b.groups!=c
     pred[~tr]=make_pipeline(StandardScaler(),Ridge(alpha=1.)).fit(d.loc[tr,cols],y[tr]).predict(d.loc[~tr,cols])
    r2=r2_score(y,pred)
    if j==0:r0=r2
    reg.append(dict(method=m,target=key,model='R'+str(j),r2=r2,increment=r2-r0,mae=abs(pred-y).mean(),rmse=np.mean((pred-y)**2)**.5,spearman=spearmanr(pred,y).statistic))
  print(m,flush=True)
 pd.DataFrame(summary).to_csv(out/'phenomenon_analysis.csv',index=False)
 pd.DataFrame(cor).to_csv(out/'partial_correlation.csv',index=False)
 pd.DataFrame(reg).to_csv(out/'cross_fitted_regression.csv',index=False)
if __name__=='__main__':run()
