import os,sys,time,json,hashlib
from pathlib import Path
import numpy as np, torch as t
from phys_tokens import load,patches
from study import stage
os.umask(0o077)
pixels=Path(os.environ['JEV_PHYSICAL_CACHE']).parent/'pixels'
root=Path('private/qwen_bf16_224')
root.mkdir(exist_ok=True)
@t.inference_mode()
def run():
    p=stage(196).parent/'197_rime_jev_20261012'
    net=load()
    meta=dict(revision=json.loads((p/'INPUT_LOCK.json').read_text())['bundle_revision'],index=hashlib.sha256((p/'private/PACKED_FRAME_INDEX.json').read_bytes()).hexdigest(),preprocess='ResizeShortest256CenterCrop224',layers=['last_hidden_state','pooler_output'],params=sum(q.numel() for q in net.parameters()))
    manifest=root/'manifest.json'
    if manifest.exists():assert json.loads(manifest.read_text())==meta
    else:manifest.write_text(json.dumps(meta))
    for i in range(984):
        dst=root/f'{i}.pt'
        if dst.exists():continue
        start=time.time()
        x=t.tensor(np.load(pixels/f'{i}.npz')['x'],device='cuda')
        towers=[];slots=[]
        for b in x.split(40):
            h=net(patches(b),grid_thw=t.tensor([[1,14,14]]*len(b),device='cuda'))
            towers.append(h.last_hidden_state.reshape(len(b),196,-1).float().mean(1).cpu())
            slots.append(h.pooler_output.reshape(len(b),49,5120).cpu())
        v=t.cat(slots);u=t.cat(towers)
        assert t.isfinite(v.float()).all() and t.isfinite(u).all()
        t.save(dict(slot=v,tower=u,seconds=time.time()-start),dst.with_suffix('.tmp'))
        dst.with_suffix('.tmp').replace(dst)
        if i%10==0:print(i,v.shape,u.shape,time.time()-start,flush=True)
if __name__=='__main__':run()
