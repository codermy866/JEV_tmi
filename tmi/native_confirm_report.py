"""Check technical confirmation coverage without reading external labels."""
from pathlib import Path
import pandas as pd
import numpy as np
p=Path('results/native')
plan=pd.read_csv(p/'source_shortlist.csv')
results=pd.read_csv(p/'source_confirmation.csv')
assert not results.duplicated(['outer','method','seed']).any()
assert np.isfinite(results[['source_auc','source_nll','gradient']]).all().all()
assert set(results.seed)=={17,29,43}
assert len(results)==3*(len(plan)+5)
assert set(zip(plan.outer,plan.method))==set((r.outer,r.method) for r in results.itertuples() if r.method!='V04')
mean=results.groupby(['outer','method'])[['source_auc','source_nll']].mean().reset_index()
baseline=mean[mean.method=='V04'].set_index('outer')
for m in ['source_auc','source_nll']:
    mean['delta_'+m]=mean[m]-mean.outer.map(baseline[m])
mean['positive_auc']=mean.delta_source_auc>0
mean.to_csv(p/'confirmation_deltas.csv',index=False)
print(mean.to_string(index=False))
