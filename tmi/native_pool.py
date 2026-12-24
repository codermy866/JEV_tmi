import torch as t,numpy as np,time
from pathlib import Path
p=Path('private/qwen_bf16_224')
tower=[];proj=[]
for i in range(984):
    f=p/f'{i}.pt'
    while not f.exists():time.sleep(5)
    d=t.load(f,map_location='cpu',weights_only=True)
    tower.append(d['tower'].numpy())
    proj.append(d['slot'].float().mean(1).numpy())
for key,values in [('towerA',tower),('projectedA',proj)]:
    a=np.stack(values).reshape(984,12,10,-1)
    assert np.isfinite(a).all()
    np.save('private/'+key+'.tmp.npy',a)
    Path('private/'+key+'.tmp.npy').replace('private/'+key+'.npy')
