"""Frozen multimodal ablation using source-fit logistic offsets and FullVar."""
import sys
import numpy as np
import torch as t
from sklearn.model_selection import StratifiedKFold
from sklearn.base import clone
import structured_base as b
from native_mil import fit,root
from native_stats import read,evaluate,out
import site_budget as s
def prior(tr,te,c,colpo):
    pre=b.joblib.load(b.stage(200)/'private/fold_features'/c/'outer.joblib')['anchor']['prior']['preprocess']
    def fold(a,i):
        if colpo:u=np.load('private_colpo.npy')[:,None]
        else:
            u=clone(pre).fit(b.clinical.iloc[a]).transform(b.clinical)
            if hasattr(u,'toarray'):u=u.toarray()
        return b.fit_lr(b.StandardScaler().fit(u[a]).transform(u),a,i)
    arr=np.zeros(len(b.y))
    arr[te]=fold(tr,te)
    for a,i in StratifiedKFold(5,shuffle=True,random_state=416).split(tr,b.y[tr]):
        arr[tr[i]]=fold(tr[a],tr[i])
    return t.tensor(arr,device='cuda',dtype=t.float32)
def run():
    X=b.loadX()
    scores={k:np.full((1,len(b.y)),np.nan) for k in ['clinical','colpo','clinical_colpo']}
    for c in b.centers:
        tr,te,x,_,off,*_=b.split(X,c,'outer')
        scores['clinical_colpo'][0,te]=off[te].cpu().numpy()
        for m in ['clinical','colpo']:
            q=prior(tr,te,c,m=='colpo')
            scores[m][0,te]=q[te].cpu().numpy()
            for seed in s.SEEDS:fit(x,tr,te,q,c,seed,'fullvar','jev_'+m)
    for name in ['clinical','colpo','oct','all']:
        scores[name+'_plus_oct' if name in ('clinical','colpo') else name]=read('jev_'+name,'fullvar')[0]
    _,h,_=evaluate(scores)
    h.to_csv(out/'multimodal_ablation.csv')
if __name__=='__main__':run()
