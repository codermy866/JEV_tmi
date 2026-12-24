"""Descriptive, patient-paired analysis of the three archived random draws."""
import json
from pathlib import Path
import numpy as np
import pandas as pd
from scipy.special import expit
import structured_base as b

def run():
    dest=Path("results/native")
    cfg=json.loads((dest/"visual_token_shape_trace.json").read_text())
    def load(folder):
        def one(i):
            with np.load(Path('private')/folder/f'{i}.npz') as f:
                return f['logits'].astype(np.float64)
        x=np.stack([one(i) for i in range(984)])
        assert np.isfinite(x).all()
        return (x[...,1]-x[...,0]+np.diff(cfg['bias'])[0])/cfg['temperature']
    a=load('replay')
    z=np.column_stack([a[:,2],load('repeat')[:,:2]])
    p=expit(z)
    i,j=np.triu_indices(3,1)
    stats=pd.DataFrame(dict(draw_pair_abs_logit=np.abs(z[:,i]-z[:,j]).mean(1),
        draw_pair_abs_prob=np.abs(p[:,i]-p[:,j]).mean(1),
        draw_pair_flip=((z[:,i]>=0)!=(z[:,j]>=0)).mean(1),
        any_flip=((z>=0).any(1)&(z<0).any(1)).astype(float),
        mean_slot_vs_draw_abs_prob=np.abs(expit(a[:,4,None])-p).mean(1),
        mean_slot_vs_draw_flip=((a[:,4,None]>=0)!=(z>=0)).mean(1),
        mean_slot_vs_gray_abs_logit=np.abs(a[:,4]-a[:,1]),
        history_vs_gray_abs_logit=np.abs(a[:,0]-a[:,1])))
    assert len(stats)==len(b.groups)==984
    h=stats.groupby(np.asarray(b.groups)).mean()
    h.loc['macro']=h.mean()
    h.loc['pooled']=stats.mean()
    h.to_csv(dest/'native_draw_stability.csv',index_label='center')
if __name__=='__main__':run()
