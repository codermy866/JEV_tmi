"""Additional native pixel control and repeated independent random-frame readings."""
from pathlib import Path
from native_replay import InterventionJEV,p,kw,score,out
from native_pilot import features
from native_stats import evaluate,paired
import numpy as np,json,os,time
from PIL import Image
import torch as t
root=Path('private/repeat')
root.mkdir(exist_ok=True)
@t.no_grad()
def run():
    net=InterventionJEV(p)
    pixels=Path(os.environ['JEV_PHYSICAL_CACHE']).parent/'pixels'
    for i in range(984):
        f=root/f'{i}.npz'
        if f.exists():continue
        start=time.time()
        x,c=features(i)
        a=np.load(pixels/f'{i}.npz')['x'].reshape(12,10,224,224,3).mean(1).round().astype('uint8')
        imgs=[Image.fromarray(u) for u in a]+[Image.new('RGB',(224,224),(128,128,128))]*8
        px=t.stack(net.encode(net.inputs(imgs)))[:12]
        scores=[]
        for seed in [29,43,0]:
            idx=t.randint(10,(12,),generator=t.Generator().manual_seed(seed*1000+i))
            v=x[t.arange(12),idx] if seed else px
            scores.append(score(net,kw(net.gray_inputs,t.cat([v,c]))).cpu().numpy())
        assert np.isfinite(scores).all()
        np.savez(root/'tmp.npz',logits=scores,seconds=time.time()-start)
        (root/'tmp.npz').replace(f)
        if i%20==0:print(i,time.time()-start,flush=True)
def report():
    dest=Path('results/native')
    trace=json.loads((dest/'visual_token_shape_trace.json').read_text())
    def load(directory):
        x=np.stack([np.load(directory/f'{i}.npz')['logits'] for i in range(984)]).astype(float)
        return (x[...,1]-x[...,0]+np.diff(trace['bias'])[0])/trace['temperature']
    z=load(root)
    a=load(out)
    from scipy.special import expit,logit
    avg=logit(expit(np.column_stack([a[:,2],z[:,:2]])).mean(1))
    scores={'pixel_mean':z[:,2][None],'three_draw_prob_mean':avg[None],'single_draw':a[:,2][None],'slot_mean':a[:,4][None]}
    c,h,d=evaluate(scores)
    h.to_csv(dest/'native_resampling.csv')
    c.to_csv(dest/'native_resampling_centers.csv',index=False)
    paired([('slot_mean','pixel_mean'),('slot_mean','three_draw_prob_mean'),('three_draw_prob_mean','single_draw')],h,d).to_csv(dest/'native_resampling_pairs.csv',index=False)
if __name__=='__main__':run();report()
