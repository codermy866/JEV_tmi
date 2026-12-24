"""Collect only complete panels; keep completion manifest separate from trained artifacts."""
import sys
from pathlib import Path
import pandas as pd
import native_stats as s
import native_outputs as o
from datetime import datetime
tags=['jev','resnet50A','resnet50B','convnext_tinyA','convnext_tinyB','vit_b_16A','towerA','projectedA','dinov2A','dinov2B','mirageA','mirageB','visionfmA','visionfmB','bare']
def panel():
    finished=[];inventory=[]
    for tag in tags:
        methods=['uniform','ABMIL','uniform_reg','fullvar','exact']
        if tag=='jev':methods+=['max','CLAM','DSMIL','DTFD','MAMMOTH','ASMIL_ema','TransMIL']
        n=sum((s.root/f'{tag}_{mode}_{c}_{seed}_{m}.npz').exists() for mode in ['oct','all'] for c in s.b.centers for seed in s.s.SEEDS for m in methods)
        if n==len(methods)*30:finished.append(tag)
        inventory.append([tag,n,len(methods)*30])
    pd.DataFrame(inventory,columns=['tag','available_fits','planned_fits']).to_csv(s.out/'completion.csv',index=False)
    return finished
if __name__=='__main__':
    ready=panel()
    print(datetime.now(),ready,flush=True)
    if 'jev' not in ready:raise RuntimeError('missing anchor')
    s.archive()
    s.report(ready)
    o.timeline()
    if '--resources' in sys.argv:o.resources(ready)
    if '--replay' in sys.argv:o.replay()
