from pathlib import Path
import json,os,collections,hashlib
import pandas as pd
import numpy as np
from safetensors import safe_open
import sys
sys.path.insert(0,"..")
from benchmark import *
out=Path('results/native')
p=Path(lock['model_bundle'])
head=json.loads((p/'adapter_vllm/decision_head.json').read_text())
l,r=head['slots']['ranges']['noul']
bias=np.diff(head['bias'][l:r])[0]
temp=json.loads((p/'calibration.json').read_text())['per_kind']['noul']
inventory=[]
with safe_open(str(p/'adapter_vllm/adapter_model.safetensors'),framework='pt') as f:
    for k in f.keys():
        assert 'visual' not in k
        shape=f.get_slice(k).get_shape()
        inventory.append([k,'x'.join(map(str,shape)),np.prod(shape)])
df=pd.DataFrame(inventory,columns=['parameter','shape','count'])
df.to_csv(out/'adapter_parameter_inventory.csv',index=False)
print(len(df),df['count'].sum(),head['verbalizer_ids'][l:r],temp,bias)
idx=json.loads((stage(196)/'private/CACHE_INDEX.json').read_text())
Q=[];H=[]
for k in keys:
    with np.load(idx[k]['path']) as a:
        Q.append(a['q'])
        H.append(a['hidden'])
Q=np.stack(Q); H=np.stack(H)
assert H.shape==(984,2,5120) and np.isfinite(H).all() and np.isfinite(Q).all()
raw=Q[:,0]*temp-bias
np.savez('private/paired196.npz',base=Q[:,1],adapted=raw,calibrated=Q[:,0],hidden=H)
print('PASS stage196',H.shape)
