"""Run with the original stage 190 runtime and stage 196 on PYTHONPATH."""
import os,time,json,sys
from pathlib import Path
from contextlib import nullcontext
import torch as t
import numpy as np
from PIL import Image
from qwen27b.interventions import InterventionJEV
from transformers.modeling_outputs import BaseModelOutputWithPooling
os.umask(0o077)
root=Path(os.environ['JEV_DATA_ROOT'])
p=next(root.glob('190_auto*'))/'model'
d=next(root.glob('196_con*'))/'private'
views=json.loads((d/'LABEL_FREE_INPUTS.json').read_text())
rows=sorted(json.loads((d/'COHORT.json').read_text()),key=lambda r:r['key'])
out=Path('private/replay')
out.mkdir(exist_ok=True)
def images(i):
    u=views[rows[i]['key']]
    paths=[u['oct_images'].get(str(j)) for j in range(1,13)]+u['colpo_paths'][:8]
    result=[]
    for f in paths+[None]*(20-len(paths)):
        if not f:result.append(Image.new('RGB',(224,224),(128,128,128)))
        else:
            with Image.open(f if Path(f).is_file() else f.replace(os.environ['JEV_OLD_PREFIX'],os.environ['JEV_NEW_PREFIX'],1)) as im:
                result.append(im.convert('RGB').resize((224,224),Image.Resampling.BILINEAR))
    return result
def kw(inputs,features):
    h=dict(inputs)
    h.pop('pixel_values')
    h['mm_encoder_outputs']={'image':BaseModelOutputWithPooling(pooler_output=tuple(features))}
    return h
def score(net,h):
    return net.model(**h,use_cache=False,logits_to_keep=1).logits[0,-1,net.ids].float()
@t.inference_mode()
def audit(net,i):
    h=net.inputs(images(i))
    trace={k:list(v.shape) for k,v in h.items()}
    assert (h['input_ids']==248056).sum()==980 and h['attention_mask'].all()
    trace.update(grid=h['image_grid_thw'][0].tolist(),image_tokens=980,ids=net.ids,bias=net.bias.tolist(),temperature=net.T)
    compare=[]
    for bare in [False,True]:
        with net.model.disable_adapter() if bare else nullcontext():
            raw=net.model.get_base_model()
            v=raw.get_image_features(h['pixel_values'],h['image_grid_thw'])
            f=v.pooler_output
            trace['slot']=list(f[0].shape)
            trace['vision']=list(v.last_hidden_state.shape)
            direct=score(net,h)
            cached=net.model(**kw(h,f),use_cache=False,output_hidden_states=True,logits_to_keep=1)
            z=cached.logits[0,-1,net.ids].float()
            t.testing.assert_close(z,direct,atol=1e-5,rtol=0)
            trace['max_replay_error_'+str(bare)]=(z-direct).abs().max().item()
            hs=cached.hidden_states
            compare.append([v.last_hidden_state.reshape(-1,1152),t.cat(tuple(f)),hs[len(hs)//2][0],hs[-1][0],hs[-1][0,-1:],z[None]])
    for name,a,b in zip(['vision','projector','middle','last','decision','logits'],*compare):
        a=a.float();b=b.float()
        trace[name+'_diff']=[(a-b).norm().item(),t.nn.functional.cosine_similarity(a,b).mean().item()]
        if len(a)>1:
            def rank(x):
                x=x[:256]-x[:256].mean(0)
                eig=t.linalg.eigvalsh(x@x.T).clamp_min(0)
                q=eig/eig.sum()
                return (-t.special.xlogy(q,q).sum()).exp().item()
            trace[name+'_rank']=[rank(a),rank(b)]
    Path('results/native/visual_token_shape_trace.json').write_text(json.dumps(trace,indent=2))
    print('PASS identity',trace)
@t.inference_mode()
def run():
    net=InterventionJEV(p)
    audit(net,next(i for i,r in enumerate(rows) if r['center']!='wuhan'))
    for i in range(len(rows)):
        dest=out/f'{i}.npz'
        if dest.exists():continue
        start=time.time()
        slot=Path(f'private/qwen_bf16_224/{i}.pt')
        while not slot.exists():time.sleep(3)
        x=t.load(slot,map_location='cuda',weights_only=True)['slot'].view(12,10,49,5120)
        h=net.inputs(images(i))
        orig=net.encode(h)
        f=t.stack(orig)
        t.save(f[12:].clone().cpu(),out/f'{i}.pt')
        idx=t.randint(10,(12,),generator=t.Generator().manual_seed(17000+i))
        rng=x[t.arange(12),idx]
        z=[]
        for prefix in [f[:12],t.stack(net.gray_features[:12]),rng,x[:,4],x.float().mean(1).to(x.dtype)]:
            z.append(score(net,kw(h,t.cat([prefix,f[12:]]))).cpu().numpy())
        assert np.isfinite(z).all()
        np.savez(out/f'{i}.tmp.npz',logits=z,seconds=time.time()-start)
        (out/f'{i}.tmp.npz').replace(dest)
        if i%10==0:print(i,time.time()-start,flush=True)
if __name__=='__main__':run()
