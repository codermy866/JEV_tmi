from sampling_operator import METHODS
from pathlib import Path
import numpy as np
import structured_base as b
for m in METHODS:
 files=list(Path('private/mil').glob('*/projectedA_*_'+m+'.npz'))
 assert len(files)==30
 for f in files:
  with np.load(f) as d:
   assert np.array_equal(d['ids'],np.where(b.groups==f.stem.split('_')[2])[0])
   assert all(np.isfinite(d[k]).all() for k in ['z','a','v','grad']) and d['grad']>0
 print(m,len(files))
