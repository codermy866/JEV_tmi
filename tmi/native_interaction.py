"""Adapter x Exact at equal frame count. Requires both 120-frame archives."""
import pandas as pd,numpy as np
from native_stats import evaluate,read,out,paired
from pathlib import Path
def run():
    pred={};pairs=[]
    for mode in ('oct','all'):
        for m in ('ABMIL','fullvar','exact'):
            for tag in ('bare','jev'):
                k=f'{tag}_{mode}_{m}'
                pred[k]=read(tag+'_'+mode,m)[0]
            pairs.append((f'jev_{mode}_{m}',f'bare_{mode}_{m}'))
    c,h,d=evaluate(pred)
    h.to_csv(out/'factorial_ablation.csv')
    paired(pairs,h,d).to_csv(out/'adapter_frame_pairs.csv',index=False)
    rows=[]
    for mode in ('oct','all'):
        for m in ('ABMIL','fullvar'):
            def contrast(a):
                return a[f'jev_{mode}_exact']-a[f'bare_{mode}_exact']-a[f'jev_{mode}_{m}']+a[f'bare_{mode}_{m}']
            delta=contrast(d)
            lo,hi=np.quantile(delta,[.025,.975])
            rows.append(dict(modality=mode,reference=m,auc_interaction=contrast(h.auc),low=lo,high=hi,p=min(1,2*(1+min((delta<=0).sum(),(delta>=0).sum()))/(1+len(delta)))))
    r=pd.DataFrame(rows).sort_values('p')
    r['holm']=np.minimum(1,np.maximum.accumulate(r.p.values*np.arange(len(r),0,-1)))
    r.to_csv(out/'adapter_interaction.csv',index=False)
if __name__=='__main__':run()
