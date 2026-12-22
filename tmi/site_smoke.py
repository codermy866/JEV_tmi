"""CPU-only synthetic integration check. No hospital records or research outputs."""
import tempfile
from pathlib import Path
from types import SimpleNamespace
import site_budget as s
from jev_interval import Scan,pool,penalty
import torch as t
import numpy as np

t.set_num_threads(1)
s.check()
t.manual_seed(77)
with tempfile.TemporaryDirectory() as tmp:
    s.ROOT=s.OUT=Path(tmp)
    s.SEEDS=(17,)
    base=SimpleNamespace(Scan=lambda d,m:Scan(8,m),pool=pool,penalty=penalty,
                         centers=['a','b'],groups=np.repeat(['a','b'],4),y=np.tile([0,1],4))
    data=(np.arange(4),np.arange(4,8),t.randn(8,12,10,8),t.ones(8,12,9)/9,t.randn(8))
    for c in base.centers:
        ix=np.flatnonzero(base.groups==c)
        fold=(np.flatnonzero(base.groups!=c),ix,*data[2:])
        plan={'alpha':{}}
        for m in s.MODELS:
            s.train_fold(base,fold,c,'outer',17,m)
            f=s.read(base,c,'outer',17,m)
            plan['alpha'][m+'_17']=[1,s.optimize([f],False),s.optimize([f],True),1.]
        (s.ROOT/f'{c}.json').write_text(s.json.dumps(plan))
    s.report(base,draws=50)
    assert len(s.pd.read_csv(s.OUT/'paired.csv'))==12
    print('PASS: synthetic CPU integration only')
