"""One-source native path gradient and identity gate. Never counts as an efficacy fit."""
import os,time,json,sys
from pathlib import Path
import torch as t
from torch.nn import functional as F
from native_replay import rows,p,InterventionJEV,kw,score,images,out
from native_slots import Slot
from native_pilot import features,loss_grad
def checkpoint_model(net):
    net.model.requires_grad_(False)
    raw=net.model.get_base_model()
    raw.gradient_checkpointing_enable(gradient_checkpointing_kwargs={'use_reentrant':False})
    for layer in raw.model.language_model.layers:
        layer.training=True
    assert not any(v.requires_grad for v in net.model.parameters())
def logit(net,z):
    logits=score(net,kw(net.gray_inputs,z))
    return (logits[1]-logits[0]+float(net.bias[1]-net.bias[0]))/net.T
def smoke(net):
    i=next(i for i,r in enumerate(rows) if r['center']!='wuhan' and (out/f'{i}.npz').exists())
    x,c=features(i)
    t.manual_seed(17)
    model=Slot(rank=8).cuda()
    opt=t.optim.AdamW(model.parameters(),lr=.00012,weight_decay=.02)
    with t.no_grad():
        ref=logit(net,t.cat([x.float().mean(1).bfloat16(),c]))
    checkpoint_model(net)
    start=time.time()
    t.cuda.reset_peak_memory_stats()
    v=model(x.float())
    z=logit(net,t.cat([v.bfloat16(),c]))
    assert t.isfinite(z)
    target=z.new_tensor(float(rows[i]['y']))
    F.binary_cross_entropy_with_logits(z,target).backward()
    norm=t.nn.utils.clip_grad_norm_(model.parameters(),float('inf'),error_if_nonfinite=True)
    assert norm>0
    reg=loss_grad(model,x,'exact')
    opt.step()
    assert all(t.isfinite(q).all() for q in model.parameters())
    result=dict(scope='single_source_technical_check',rank=8,trainable=sum(v.numel() for v in model.parameters()),grad_norm=norm.item(),exact=reg,peak_MiB=t.cuda.max_memory_allocated()/2**20,elapsed=time.time()-start,init_logit_error=abs((ref-z).item()))
    print(result,flush=True)
    Path('private/t1.json').write_text(json.dumps(result))
if __name__=='__main__':
    net=InterventionJEV(p)
    smoke(net)
