"""Source-only first-order diagnostic. Does the common score correction stay common
after propagation through the shared network? No parameter updates are made."""
import numpy as np
import pandas as pd
import torch as t
from torch.func import functional_call, jvp
from .train import b,rows,filename,seeds
from .pages import P
from .audit import write
from .clinical import features,offset
from .loss import direction,adjust


def check(model,x,off,ids):
    h = b.groups[ids]
    M = t.tensor(np.unique(h)[:,None]==h,dtype=t.float64,device=x.device)
    d = t.as_tensor(direction(off[ids],b.y[ids],h),device=x.device)
    theta = dict(model.named_parameters())

    def predict(tensors):
        return b.pool(*functional_call(model,tensors,(x,)))[1]
    z = predict(theta)
    penalty = adjust(z,d,False)
    grad = t.autograd.grad(penalty,z,retain_graph=True)[0]
    weights = t.autograd.grad(penalty,tuple(theta.values()))
    grad_sq = sum(g.double().square().sum() for g in weights)
    with t.no_grad():
        _,product = jvp(predict,(theta,),(dict(zip(theta,weights)),))
    g = grad.double()
    v = product.double()
    # Chain rule correctness: <g,J J^T g> = ||J^T g||^2.
    t.testing.assert_close(g@v,grad_sq,rtol=3e-4,atol=1e-6)
    def energy(z):
        projection = ((M @ z)/M.sum(1)) @ M
        return (z-projection).square().sum().item(),z.square().sum().item()
    before,total = energy(g)
    after,size = energy(v)
    assert before<1e-10
    return before,total,after,size


def main():
    t.set_num_threads(1)
    x=t.tensor(np.load('private/projectedA.npy'),device='cuda')
    with np.load(P/'source_norm.npz') as a:
        x=((x-t.tensor(a['mu'],device='cuda'))/t.tensor(a['sd'],device='cuda').clamp_min(1e-5)).clamp(-6,6)
    off=offset(features(rows),b.y,np.arange(len(rows))).astype('float32')
    results=[]
    for s in seeds:
        for state in ('initial','trained'):
            t.manual_seed(s)
            model=b.Net(5120)
            if state=='trained':
                path=filename('common','all','external',s,'Bound').with_suffix('.pt')
                model.load_state_dict(t.load(path,map_location='cpu',weights_only=True))
            model=model.cuda().eval()
            order=np.random.default_rng(s).permutation(len(rows))
            values=[check(model,x[i],off,i) for i in (order[j:j+64] for j in range(0,len(order),64))]
            a,n,c,u=np.sum(values,axis=0)
            ratios=[v[2]/v[3] for v in values if v[3]>0]
            results.append(dict(state=state,seed=s,batches=len(values),nonzero=len(ratios),
                                within_score_ratio=a/n,within_kernel_ratio=c/u,median_kernel=np.median(ratios)))
    df=pd.DataFrame(results)
    write(df,'tangent')
    print(df.to_string(index=False))


if __name__=='__main__':
    main()
