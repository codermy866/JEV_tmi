"""Summarize small inner validation, no target-center metrics."""
import pandas as pd,numpy as np
from pathlib import Path
p=Path('results/native')
a=pd.read_csv(p/'visual_slot_compression.csv')
assert len(a)==50 and not a.duplicated(['outer','trial','method']).any()
assert np.isfinite(a[['source_auc','source_nll','gradient_norm']]).all().all()
base=a[a.method=='V04'].set_index(['outer','trial'])
a=a.join(base[['source_auc','source_nll']],on=['outer','trial'],rsuffix='_mean')
a['delta_auc']=a.source_auc-a.source_auc_mean
a['delta_nll']=a.source_nll-a.source_nll_mean
a['params']=a.method.map({'V04':0,'V05':5120,'V07':87040,'V08':87040,'V09':87040})
r=a.groupby(['trial','method'])[['source_auc','source_nll','delta_auc','delta_nll','gradient_norm']].mean()
r['positive_auc_folds']=a.assign(win=a.delta_auc>0).groupby(['trial','method']).win.sum()
r.to_csv(p/'source_screen_summary.csv')
a['advance']=(a.delta_auc>0)|((a.delta_auc==0)&(a.delta_nll<0))
q=a.sort_values(['outer','source_auc','source_nll','params','trial'],ascending=[True,False,True,True,True]).drop_duplicates(['outer','method'])
q[q.advance].groupby('outer').head(3).to_csv(p/'source_shortlist.csv',index=False)
print(r.round(5).to_string())
