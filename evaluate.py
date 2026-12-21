from benchmark import centers, groups, y, stage, json, np, pd, expit, roc_auc_score, log_loss
from sklearn.metrics import average_precision_score

def read_mil():
    base=stage(203)/'private/recent_runs'
    models={}
    for path in sorted((base/'enshi').glob('TRACK_*.npz')):
        pred=np.full(len(y),np.nan)
        for center in centers:
            folder=base/center
            lock=json.loads((folder/(path.stem+'_SELECTION_LOCK.json')).read_text())
            assert not lock.get('outer_labels_used',False)
            assert set(lock['source_indices'])==set(np.flatnonzero(groups!=center))
            with np.load(folder/path.name) as data:
                test=data['test']
                np.testing.assert_array_equal(test,np.flatnonzero(groups==center))
                logits=data['seed_logits'] if 'seed_logits' in data else data['full_logits']
                assert logits.shape==(3,len(test))
                pred[test]=expit(logits).mean(0)
        models[path.stem]=pred
    assert len(models)==36
    return models

def metrics(target,p):
    return dict(n=len(p),positive=target.sum(),auc=roc_auc_score(target,p),
                ap=average_precision_score(target,p),nll=log_loss(target,p),
                brier=np.mean((target-p)**2))

def bootstrap_weights():
    rng=np.random.default_rng(20261220)
    w=np.zeros((3000,len(y)),dtype=np.float64)
    for center in centers:
        for label in (0,1):
            ix=np.flatnonzero((groups==center)&(y==label))
            w[:,ix]=rng.multinomial(len(ix),np.full(len(ix),1/len(ix)),len(w))
    return w

def bootstrap_auc(w,p):
    result=np.zeros(len(w))
    for center in centers:
        ix=np.flatnonzero(groups==center)
        ix=ix[np.argsort(p[ix])]
        starts=np.r_[0,np.flatnonzero(np.diff(p[ix]))+1]
        pos=np.add.reduceat(w[:,ix]*y[ix],starts,axis=1)
        neg=np.add.reduceat(w[:,ix]*(1-y[ix]),starts,axis=1)
        wins=(pos*(neg.cumsum(1)-.5*neg)).sum(1)
        result+=wins/(pos.sum(1)*neg.sum(1))
    return result/len(centers)

models=dict(np.load('private_predictions.npz'))
models.update(read_mil())
unique=np.load(stage(204)/'private/P1_UNIQUE_COMMON_ELIGIBLE.npy').astype(bool)
assert unique.sum()==967
summary=[]
details=[]
draws={}
points={}
w=bootstrap_weights()
for name,p in models.items():
    assert np.isfinite(p).all()
    for cohort,mask in [('full',np.ones(len(y),bool)),('unique',unique)]:
        scores=[]
        for center in centers:
            ix=mask&(groups==center)
            scores.append(metrics(y[ix],p[ix]))
            details.append(dict(name=name,cohort=cohort,center=center,**scores[-1]))
        macro=np.mean([s['auc'] for s in scores])
        row=dict(name=name,cohort=cohort,macro=macro,**metrics(y[mask],p[mask]))
        if cohort=='full':
            loss=-np.log(np.clip(np.where(y,p,1-p),1e-15,1))
            draws[name]=np.array([bootstrap_auc(w,p),w@loss/len(y)])
            points[name]=np.array([macro,row['nll']])
            row['low'],row['high']=np.quantile(draws[name][0],[.025,.975])
        summary.append(row)
comparisons=[]
pairs=[(name,ref) for name in models for ref in ('G0','B0','B1','nested') if name!=ref]
pairs.extend([('oof_mean','in_mean'),('balanced_stats','oof_stats'),
              ('oof_interaction','oof_stats'),('oof_stats','oof_mean'),
              ('oof_gap','oof_mean'),('early_stats','early_mean')])
for name,ref in pairs:
    row=dict(model=name,reference=ref)
    for i,key in enumerate(['macro','nll']):
        row[key]=points[name][i]-points[ref][i]
        row[key+'_low'],row[key+'_high']=np.quantile(draws[name][i]-draws[ref][i],[.025,.975])
    comparisons.append(row)
pd.DataFrame(summary).to_csv('summary.csv',index=False)
pd.DataFrame(details).to_csv('centers.csv',index=False)
pd.DataFrame(comparisons).to_csv('paired.csv',index=False)
