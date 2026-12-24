"""Aggregates only. Run after matching model stages finish."""
import json,time
import numpy as np,pandas as pd
from pathlib import Path
from native_stats import evaluate,paired,out
import torch as t
p=Path('private')
def replay():
    trace=json.loads((out/'visual_token_shape_trace.json').read_text())
    a=[];times=[]
    for i in range(984):
        with np.load(p/'replay'/f'{i}.npz') as f:
            assert f['logits'].shape==(5,2) and np.isfinite(f['logits']).all()
            a.append(f['logits'].astype(float))
            times.append(float(f['seconds']))
    x=np.stack(a)
    z=(x[...,1]-x[...,0]+np.diff(trace['bias'])[0])/trace['temperature']
    names=['historical_input','no_oct','random_frame','center_frame','mean_slot']
    pred={k:z[:,j][None] for j,k in enumerate(names)}
    c,h,d=evaluate(pred)
    h['joint_five_pass_wall_s_per_patient']=np.mean(times)
    h['oct_slots']=12
    h['input_length']=trace['input_ids'][1]
    h['available_oct_frames']=h.index.map(dict(zip(names,[12,0,12,12,120])))
    h.to_csv(out/'native_jev_adaptation.csv')
    c.to_csv(out/'native_centers.csv',index=False)
    paired([('mean_slot',k) for k in names[:-1]],h,d).to_csv(out/'exploratory_native_pairs.csv',index=False)
def timeline():
    times=pd.read_csv(p/'gpu.csv',names=['time','device','util','mem','power'],skipinitialspace=True)
    times['minute_CST']=pd.to_datetime(times.time).dt.floor('min')
    times.groupby(['minute_CST','device']).agg(samples=('util','size'),mean_util_pct=('util','mean'),peak_MiB=('mem','max'),mean_watts=('power','mean')).round(2).to_csv(out/'gpu_timeline.csv')
def resources(tags):
    entries=[]
    for tag in tags:
        path=p/tag
        if tag=='bare':
            file=p/'bare.npy'
            a=np.load(file,mmap_mode='r')
            assert a.shape==(984,12,10,5120)
            for i in range(984):
                part=np.load(p/'bare'/f'{i}.npy')
                assert np.isfinite(part).all() and np.array_equal(part.reshape(12,10,5120),a[i])
            entries.append(dict(tag=tag,protocol='A',preprocess='256 shortest bilinear crop 224',layer='adapter off final decision minus gray',n=984,frames=118080,embedding_dim=5120,cache_bytes=file.stat().st_size))
            continue
        if tag=='jev':
            entries.append(dict(tag=tag,protocol='A',preprocess='256 shortest bilinear crop 224',layer='adapted final decision minus gray',n=984,frames=118080,embedding_dim=5120,cache_bytes=(__import__('structured_base').BASE/'frame_hidden.npy').stat().st_size))
            continue
        src=p/'qwen_bf16_224' if tag in ['projectedA','towerA'] else path
        info=json.loads((src/'manifest.json').read_text())
        a=np.load(path.with_suffix('.npy'),mmap_mode='r')
        assert a.shape[:3]==(984,12,10) and all(np.isfinite(a[i:i+20]).all() for i in range(0,984,20))
        seconds=[];elapsed=[];peak=[]
        if src==path:
            for i in range(984):
                with np.load(src/f'{i}.npz') as f:
                    seconds.append(float(f['seconds']))
                    elapsed.append(float(f['elapsed']))
                    peak.append(float(f['mem']))
        else:
            # The recorded shared tower time includes I/O, not separate tower/merger timings.
            for i in range(984):
                elapsed.append(t.load(src/f'{i}.pt',map_location='cpu',mmap=True,weights_only=True)['seconds'])
        entries.append(dict(tag=tag,protocol=tag[-1],preprocess=info['preprocess'],layer=info.get('layer',tag),n=984,frames=118080,embedding_dim=a.shape[-1],cache_bytes=path.with_suffix('.npy').stat().st_size,encoder_params=info['params'],encoder_wall_s_per_patient=np.mean(seconds) if seconds else None,extraction_wall_s_per_patient=np.mean(elapsed),peak_process_MiB=max(peak) if peak else None,weight_sha_or_revision=info.get('sha',info.get('revision'))))
    pd.DataFrame(entries).to_csv(out/'backbone_preprocessing.csv',index=False)
if __name__=='__main__':
    import sys
    timeline()
    if len(list((p/'replay').glob('[0-9]*.npz')))==984:replay()
    if len(sys.argv)>1:resources(sys.argv[1:])
