"""Bootstrap within hospital and class. No patient-level outputs leave private/."""
import numpy as np,pandas as pd
import structured_base as b
from pathlib import Path
import site_budget as s
from scipy.special import expit
from site_intervals import counts
from sklearn.metrics import average_precision_score,roc_auc_score
from sklearn.linear_model import LogisticRegression
from sklearn.preprocessing import StandardScaler
out=Path('results/native')
root=Path('private/mil')
def scalar(y,z):
    p=expit(z)
    a=p>=.5
    pos=y==1
    se=a[pos].mean()
    sp=1-a[~pos].mean()
    bins=np.minimum((10*p).astype(int),9)
    return dict(auc=roc_auc_score(y,z),ap=average_precision_score(y,z),brier=np.mean((p-y)**2),nll=s.nll(y,z),ece=np.abs(np.bincount(bins,weights=p-y)).sum()/len(y),sensitivity=se,specificity=sp,f1=2*(a&pos).sum()/max(1,a.sum()+pos.sum()))
def bootstrap(y,z):
    w=counts(y)
    pos=y==1
    neg=~pos
    a=z[:,pos,None]-z[:,None,neg]
    return ((w[:,pos]@((a>0)+.5*(a==0)).mean(0))*w[:,neg]).sum(1)/(pos.sum()*neg.sum())
def evaluate(pred):
    rows=[];boot={}
    for name,z in pred.items():
        assert np.isfinite(z).all() and z.ndim==2 and z.shape[1]==984
        draws=[]
        for c in b.centers:
            i=b.groups==c
            y=b.y[i]
            values=pd.DataFrame([scalar(y,v[i]) for v in z]).mean().to_dict()
            rows.append(dict(method=name,center=c,**values))
            draws.append(bootstrap(y,z[:,i]))
        boot[name]=np.mean(draws,0)
    centers=pd.DataFrame(rows)
    summary=centers.groupby('method').mean(numeric_only=True)
    summary['worst_auc']=centers.groupby('method').auc.min()
    for k in boot:summary.loc[k,['auc_low','auc_high']]=np.quantile(boot[k],[.025,.975])
    return centers,summary,boot
def paired(pairs,summary,boot):
    rows=[]
    for m,r in pairs:
        assert m in boot and r in boot
        d=boot[m]-boot[r]
        l,h=np.quantile(d,[.025,.975])
        rows.append(dict(method=m,ref=r,delta=summary.loc[m,'auc']-summary.loc[r,'auc'],low=l,high=h,p=min(1.,2*(1+min(sum(d<=0),sum(d>=0)))/(1+len(d)))))
    df=pd.DataFrame(rows).sort_values('p')
    df['holm']=np.minimum(1,np.maximum.accumulate(df.p.values*np.arange(len(df),0,-1)))
    return df
def archive():
    f=np.load('private/paired196.npz')
    pred={k:f[k][None] for k in ['adapted','base','calibrated']}
    for j,m in enumerate(['adapted','base']):
        x=f['hidden'][:,j]
        z=np.zeros(len(x))
        for c in b.centers:
            te=b.groups==c
            xx=StandardScaler().fit(x[~te]).transform(x)
            z[te]=b.fit_lr(xx,np.flatnonzero(~te),np.flatnonzero(te))
        pred[m+'_linear']=z[None]
    centers,summary,boot=evaluate(pred)
    summary.to_csv(out/'adapter_main_effect.csv')
    centers.to_csv(out/'adapter_centers.csv',index=False)
    paired([('adapted','base'),('adapted_linear','base_linear')],summary,boot).to_csv(out/'adapter_pairs.csv',index=False)
def read(tag,m):
    from sampling_operator import cache_root
    z=np.full((3,984),np.nan)
    budget=[]
    for c in b.centers:
        for j,seed in enumerate(s.SEEDS):
            with np.load(cache_root(root,m)/f'{tag}_{c}_{seed}_{m}.npz') as f:
                i=f['ids']
                np.testing.assert_array_equal(i,np.flatnonzero(b.groups==c))
                z[j,i]=f['z']
                budget.append([f[k].item() for k in ['train','infer','mem','params']])
    a=np.array(budget)
    return z,dict(method=tag+'_'+m,gpu_wall_hours=a[:,0].sum()/3600,infer_ms_patient=a[:,1].sum()*1000/(984*3),peak_process_MiB=a[:,2].max(),allocated_params=a[:,3].max())
def report(tags):
    pred={};budget=[];sota=[];bb=[]
    for tag in tags:
        for mode in ['all','oct']:
            prefix=tag+'_'+mode
            for m in ['uniform','ABMIL','uniform_reg','fullvar','exact']+(['max','CLAM','DSMIL','DTFD','MAMMOTH','ASMIL_ema','TransMIL'] if tag=='jev' else []):
                k=prefix+'_'+m
                pred[k],r=read(prefix,m)
                budget.append(r)
                if m=='exact':bb.append((k,prefix+'_fullvar'))
                if tag=='jev' and m not in ['exact','fullvar']:sota.append((prefix+'_exact',k))
    c,h,d=evaluate(pred)
    c.to_csv(out/'backbone_centers.csv',index=False)
    c[c.method.str.startswith('jev_')].to_csv(out/'sota_per_center.csv',index=False)
    h[h.index.str.startswith('jev_')].to_csv(out/'sota_main.csv')
    for mode,name in [('oct','oct_only'),('all','multimodal')]:
        h[h.index.str.contains('_'+mode+'_')].to_csv(out/f'backbone_{name}.csv')
    budget=pd.DataFrame(budget)
    budget.to_csv(out/'backbone_efficiency.csv',index=False)
    budget[budget.method.str.startswith('jev_')].to_csv(out/'sota_compute_budget.csv',index=False)
    pd.concat([paired(bb,h,d).assign(family='backbone'),paired(sota,h,d).assign(family='MIL'),pd.read_csv(out/'adapter_pairs.csv').assign(family='adapter')]).to_csv(out/'paired_bootstrap.csv',index=False)
if __name__=='__main__':
    import sys
    archive()
    if len(sys.argv)>1:report(sys.argv[1:])
