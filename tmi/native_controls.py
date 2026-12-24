"""Technical native controls on the disjoint source subset. No held-centre tuning."""
import time,json,os
from pathlib import Path
import torch as t
from torch import nn
from torch.nn import functional as F
import pandas as pd
import numpy as np
from PIL import Image
from native_expand import split
from native_train import checkpoint_model,logit
from native_replay import p,InterventionJEV,rows
from native_pilot import features
from native_slots import Slot
dst=Path('private/control')
dst.mkdir(exist_ok=True)
class Branch(nn.Module):
    def __init__(self,proj,rank):
        super().__init__()
        self.a=nn.Linear(proj.in_features,rank,bias=False)
        self.b=nn.Linear(rank,proj.out_features,bias=False)
        nn.init.zeros_(self.b.weight)
    def forward(self,layer,args,y):
        return y+self.b(self.a(args[0].float())).to(y.dtype)
def trial(net,i,mode,rank=0,gap=None):
    t.manual_seed(17)
    x,c=features(i)
    h=net.model.get_base_model().model
    slot=Slot(rank=8).cuda()
    adapters=nn.ModuleList()
    hooks=[]
    params=list(slot.parameters())
    if mode.startswith('T3'):
        for name in (['q_proj','v_proj'] if mode=='T3' else ['o_proj']):
            q=getattr(h.language_model.layers[-1].self_attn,name)
            add=Branch(q,rank).cuda()
            if gap is not None:
                assert gap.shape==(q.out_features,)
                with t.no_grad():
                    add.a.weight.zero_()
                    add.b.weight[:,0].copy_(gap/(gap.norm()+1e-6))
            hooks.append(q.register_forward_hook(add))
            adapters.append(add)
        params+=list(adapters.parameters())
    elif mode=='T2':
        # For an affine last merger projection, updating its bias shifts every projected token equally.
        bias=h.visual.merger.linear_fc2.bias
        if bias is None:raise RuntimeError('no projection bias')
        shift=nn.Parameter(t.zeros_like(bias,dtype=t.float32))
        params.append(shift)
        x=x.float()+shift
    optimizer=t.optim.AdamW(params,lr=.00012,weight_decay=.02)
    t.cuda.reset_peak_memory_stats()
    start=time.time()
    try:
        z=slot(x.float())
        logits=logit(net,t.cat([z.bfloat16(),c]))
        loss=F.binary_cross_entropy_with_logits(logits,logits.new_tensor(float(rows[i]['y'])))
        loss.backward()
        norm=t.nn.utils.clip_grad_norm_(params,float('inf'),error_if_nonfinite=True)
        extra=t.nn.utils.clip_grad_norm_(params[3:],float('inf'),error_if_nonfinite=True) if mode!='T1' else None
        optimizer.step()
        assert norm>0 and all(t.isfinite(q).all() for q in params)
        return dict(mode=mode,rank=rank,trainable=sum(q.numel() for q in params),gradient=norm.item(),additional_gradient=extra.item() if extra is not None else None,seconds=time.time()-start,peak_MiB=t.cuda.max_memory_allocated()/2**20)
    finally:
        for h in hooks:h.remove()
@t.no_grad()
def fixed(net,i):
    a,c=features(i)
    x=a.float()
    rng=t.Generator().manual_seed(17+int(i))
    perm=t.rand((12,10,49),generator=rng).argsort(-1)
    shuffled=x.gather(2,perm.to(x.device)[...,None].expand_as(x))
    pixels=Path(os.environ['JEV_PHYSICAL_CACHE']).parent/'pixels'
    rgb=np.load(pixels/f'{i}.npz')['x'].reshape(12,10,224,224,3).mean(1).round().astype('uint8')
    imgs=[Image.fromarray(u) for u in rgb]+[Image.new('RGB',(224,224),(128,128,128))]*8
    px=t.stack(net.encode(net.inputs(imgs)))[:12]
    variants={'V03_pixel':px,'V04_mean':x.mean(1),'permute_positions':shuffled.mean(1),'pooled':x.mean((1,2))[:,None].expand(-1,49,-1)}
    s={k:logit(net,t.cat([v.bfloat16(),c])).item() for k,v in variants.items()}
    saved=np.load(f'private/replay/{i}.npz')['logits']
    for name,j in [('random',2),('center',3)]:
        s[name]=float((np.diff(saved[j])[0]+net.bias[1]-net.bias[0])/net.T)
    assert np.isfinite(list(s.values())).all()
    return s
if __name__=='__main__':
    import fcntl
    lock=(dst/'control.lock').open('a')
    fcntl.flock(lock,fcntl.LOCK_EX)
    if Path('results/native/source_spatial_controls.csv').exists():raise SystemExit(0)
    net=InterventionJEV(p)
    checkpoint_model(net)
    i=split['enshi'][0][0]
    result=[]
    with t.no_grad():
        values=[]
        for j in split['enshi'][0][:4]:
            a,c=features(j)
            from native_replay import kw
            inputs=kw(net.gray_inputs,t.cat([a.float().mean(1).bfloat16(),c]))
            v=net.model(**inputs,use_cache=False,output_hidden_states=True,logits_to_keep=1)
            h=v.hidden_states[-1][0].float()
            mask=inputs['input_ids'][0]==248056
            values.append(h[~mask].mean(0)-h[mask].mean(0))
            del v
        gap=t.stack(values).mean(0)
    for mode,r in [('T1',0),('T2',0),('T3',4),('T3',8),('T3',1),('T3',16),('T3_output_standard',1),('T3_output_gap',1)]:
        row=trial(net,i,mode,r,gap if mode.endswith("gap") else None)
        print(row,flush=True)
        result.append(row)
        pd.DataFrame(result).to_csv('results/native/native_gradient_smoke.csv',index=False)
    net.model.eval()
    from sklearn.metrics import roc_auc_score
    stats=[]
    for c in split:
        if c=='wuhan':continue
        va=split[c][1]
        for j in va:
            f=dst/f'{j}.json'
            if not f.exists():f.write_text(json.dumps(fixed(net,j)))
        table=pd.DataFrame([json.loads((dst/f'{j}.json').read_text()) for j in va])
        y=np.array([float(rows[j]['y']) for j in va])
        for k,z in table.items():
            stats.append(dict(source=c,method=k,auc=roc_auc_score(y,z),nll=np.logaddexp(0,(1-2*y)*z).mean(),mean_abs_logit_shift=(z-table.V04_mean).abs().mean()))
        print(c,flush=True)
    pd.DataFrame(stats).to_csv('results/native/source_spatial_controls.csv',index=False)
