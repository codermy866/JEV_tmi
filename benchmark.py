"""PALE-JEV, frozen feature nested leave-one-center-out benchmark."""
import os
os.umask(0o077)
for var in ['OPENBLAS_NUM_THREADS','OMP_NUM_THREADS','MKL_NUM_THREADS']:
    os.environ[var]='1'
import hashlib
import json
from pathlib import Path
import joblib
import numpy as np
import pandas as pd
from scipy.optimize import minimize
from scipy.special import expit
from sklearn.ensemble import ExtraTreesClassifier, HistGradientBoostingClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score, log_loss
from sklearn.preprocessing import StandardScaler

root=Path(os.environ["JEV_DATA_ROOT"])
def stage(number):
    path,=root.glob(f'{number}_*')
    return path
def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()
lock=json.loads((root/'197_rime_jev_20261012/INPUT_LOCK.json').read_text())
cohort=Path(lock['cohort_path'])
assert digest(cohort)==lock['cohort_sha256']
rows=sorted(json.loads(cohort.read_text()),key=lambda r:r['key'])
keys=[r['key'] for r in rows]
y=np.array([r['y'] for r in rows],int)
groups=np.array([r['center'] for r in rows])
centers=np.unique(groups)
assert len(set(keys))==len(rows)==984 and sum(y)==303
clinical=pd.DataFrame(rows)[['age','hpv','tct']]
private=stage(209)/'private'
def archived(name):
    data=json.loads((private/f'{name}_PATIENT_PREDICTIONS.json').read_text())
    assert keys==data['patient_keys']
    return np.array(data['probability'])

def summarize(h,mask):
    count=mask.sum(2)
    sites=count>0
    def within(x):
        return (x*mask[...,None]).sum(2)/np.maximum(count,1)[...,None]
    def across(x):
        return (x*sites[...,None]).sum(1)/np.maximum(sites.sum(1),1)[:,None]
    means=within(h)
    mu=across(means)
    spread=np.sqrt(across((means-mu[:,None])**2))
    local=np.sqrt(across(within((h-means[:,:,None])**2)))
    # Jensen gaps of signed responses at three fixed scales.
    gaps=[]
    for scale in (0.5,2.,8.):
        for sign in (-1,1):
            def response(x):
                return -np.expm1(-scale*np.maximum(sign*x,0))
            gaps.append(across(within(response(h))-response(means)))
    return mu,np.column_stack([mu,local,spread]),np.column_stack([mu,*gaps])

def load(outer,held):
    path=stage(200)/'private/fold_features'/outer/(held+'.joblib')
    part=joblib.load(path)
    tr=np.flatnonzero((groups!=outer)&(groups!=held))
    val=np.flatnonzero(groups==(outer if held=='outer' else held))
    anchor=part['anchor']
    for source in (part['train'],part['projection']['training_patients'],anchor['train']):
        np.testing.assert_array_equal(source,tr)
    assert part['repair']['version']=='FR1'
    oof=[]
    cache_hash=digest(path)
    for seed in (17,29,43):
        folder=private/'oof'/outer/held
        receipt=json.loads((folder/f'seed{seed}_SPLIT.json').read_text())
        file=folder/f'seed{seed}.npz'
        assert receipt['original_feature_cache_sha256']==cache_hash
        assert receipt['source_patient_exclusion_verified'] and digest(file)==receipt['oof_sha256']
        with np.load(file) as data:
            np.testing.assert_array_equal(data['source'],tr)
            oof.append(data['anchor'])
    z=anchor['anchor'].copy()
    cross=z.copy()
    cross[tr]=np.mean(oof,axis=0)
    x=anchor['prior']['preprocess'].transform(clinical)
    if hasattr(x,'toarray'):
        x=x.toarray()
    mean,stats,gap=summarize(part['h'],part['valid'])
    return tr,val,x,z,cross,mean,stats,gap

def residual(x,offset,tr,val,penalty,balanced):
    x=StandardScaler().fit(x[tr]).transform(x)
    weights=np.ones(len(tr))
    if balanced:
        _,idx,counts=np.unique(groups[tr],return_counts=True,return_inverse=True)
        weights=1/counts[idx]
    weights/=weights.sum()
    def objective(w):
        score=offset[tr]+x[tr]@w
        loss=weights@(np.logaddexp(0,score)-y[tr]*score)
        grad=x[tr].T@(weights*(expit(score)-y[tr]))
        return loss+penalty*(w@w)/2,grad+penalty*w
    fit=minimize(objective,np.zeros(x.shape[1]),jac=True,method='L-BFGS-B')
    assert fit.success
    return expit(offset[val]+x[val]@fit.x)

def predict(data,selected=None):
    tr,val,x,z,cross,mean,stats,gap=data
    output={('G0',0):expit(z[val])}
    def needed(name,value):
        return selected is None or selected[name]==value
    fused=np.column_stack([x,stats])
    for name,features in [('clinical',x),('OCT',stats),('early_mean',np.c_[x,mean]),('early_stats',fused)]:
        for c in (.001,.01,.1,1.,10.):
            if needed(name,c):
                train=StandardScaler().fit(features[tr]).transform(features)
                model=LogisticRegression(C=c,max_iter=1500).fit(train[tr],y[tr])
                output[name,c]=model.predict_proba(train[val])[:,1]
    for leaf in (5,15,35):
        for name,model in [
            ('extra_trees',ExtraTreesClassifier(n_estimators=160,min_samples_leaf=leaf,random_state=17)),
            ('boosting',HistGradientBoostingClassifier(max_iter=70,max_leaf_nodes=5,
                learning_rate=.05,min_samples_leaf=leaf,l2_regularization=2,early_stopping=False,random_state=17))]:
            if needed(name,leaf):
                output[name,leaf]=model.fit(fused[tr],y[tr]).predict_proba(fused[val])[:,1]
    for name,feat,offset in [('in_mean',mean,z),('oof_mean',mean,cross),('oof_stats',stats,cross),
                              ('oof_gap',gap,cross),('balanced_stats',stats,cross),
                              ('oof_interaction',np.c_[stats,stats*np.tanh(cross[:,None]/2)],cross)]:
        for penalty in (.003,.03,.3,3.,30.):
            if needed(name,penalty):
                output[name,penalty]=residual(feat,offset,tr,val,penalty,name=='balanced_stats')
    return output

def choose(table):
    near=table[table.auc>=table.auc.max()-.002]
    return near.sort_values(['nll','name','value']).iloc[0]

def run():
    predictions={}
    search=[]
    selections=[]
    for outer in centers:
        scores=[]
        for held in centers[centers!=outer]:
            data=load(outer,held)
            target=y[data[1]]
            for (name,value),prob in predict(data).items():
                scores.append(dict(outer=outer,held=held,name=name,value=value,
                                   auc=roc_auc_score(target,prob),nll=log_loss(target,prob)))
        search.extend(scores)
        table=pd.DataFrame(scores).groupby(['name','value'],as_index=False)[['auc','nll']].mean()
        selected={}
        for name,group in table.groupby('name'):
            best=choose(group)
            selected[name]=best.value
            selections.append(dict(outer=outer,**best.to_dict()))
        winner=choose(table)
        selections.append(dict(outer=outer,policy='nested',**winner.to_dict()))
        data=load(outer,'outer')
        output=predict(data,selected)
        output['nested',0]=output[winner['name'],winner.value]
        for (name,value),prob in output.items():
            predictions.setdefault(name,np.full(len(y),np.nan))[data[1]]=prob
        print(outer,winner.to_dict(),flush=True)
    np.testing.assert_allclose(predictions['G0'],archived('G0'),atol=1e-7)
    for name in ['B0','B1']:
        predictions[name]=archived(name)
    assert np.isfinite(list(predictions.values())).all()
    np.savez_compressed('private_predictions.npz',**predictions)
    pd.DataFrame(search).to_csv('inner.csv',index=False)
    pd.DataFrame(selections).to_csv('selection.csv',index=False)

if __name__=='__main__':
    run()
