"""Frozen native heads. Each scalar is fitted strictly within its source hospitals."""
import json
import numpy as np,pandas as pd
from native_stats import b,s,out,evaluate,paired
from pathlib import Path
def run():
    trace=json.loads((out/'visual_token_shape_trace.json').read_text())
    files=[Path(f'private/replay/{i}.npz') for i in range(984)]
    x=np.stack([np.load(f)['logits'] for f in files]).astype(float)
    assert x.shape==(984,5,2) and np.isfinite(x).all()
    z=(x[...,1]-x[...,0]+np.diff(trace['bias'])[0])/trace['temperature']
    ref=z[:,1]
    preds={'reference':ref[None]}
    logs=[]
    tests=[]
    for j,m in [(0,'historic'),(2,'random'),(3,'center'),(4,'mean')]:
        delta=z[:,j]-ref
        np.testing.assert_allclose(ref+delta,z[:,j])
        for policy in ['fixed','avg','guard']:
            scores=np.full(984,np.nan)
            for c in b.centers:
                folds=[]
                for h in b.centers:
                    if c==h:continue
                    i=b.groups==h
                    folds.append((b.y[i],ref[i],delta[None,i]))
                gamma=1. if policy=='fixed' else s.optimize(folds,policy=='guard')
                i=b.groups==c
                scores[i]=z[i,j] if gamma==1. else ref[i]+gamma*delta[i]
                logs.append(dict(method=m,policy=policy,outer=c,gamma=gamma,
                    mean_abs_increment=np.abs(gamma*delta[i]).mean(),sd_increment=(gamma*delta[i]).std(),
                    excess_nll=s.nll(b.y[i],scores[i])-s.nll(b.y[i],ref[i])))
            preds[m+'_'+policy]=scores[None]
        tests.append((m+'_guard',m+'_avg'))
    centers,summary,bootstrap=evaluate(preds)
    pd.DataFrame(logs).to_csv(out/'native_gamma.csv',index=False)
    summary.to_csv(out/'native_calibration.csv')
    paired(tests,summary,bootstrap).to_csv(out/'native_calibration_pairs.csv',index=False)
if __name__=='__main__':run()
