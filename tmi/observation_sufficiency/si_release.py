"""Reduce small cells before local staging. Retain full tables only under private/."""
from pathlib import Path
import shutil,pandas as pd,numpy as np
d=Path('results/selective_invariance');pr=Path('private/full_tables')
pr.mkdir(exist_ok=True)
for name in ['conditional_value','directional_influence','group_profile','harm_benefit','03_conditional_value','04_correction_damage','05_harm_benefit','06_directional_influence']:
 p=d/(name+'.csv');f=pd.read_csv(p)
 if (f.n<10).any():
  shutil.copy(p,pr/p.name)
  f[f.n>=10].to_csv(p,index=False)
 assert pd.read_csv(p).n.min()>=10
for p in d.glob('*.csv'):
 a=pd.read_csv(p)
 assert not set(a.columns)&{'patient','patient_id','case_id','key','ids','image','prediction','y','z','off'}
 assert not np.isinf(a.select_dtypes(include='number')).any().any(),p
print('release checks passed')
