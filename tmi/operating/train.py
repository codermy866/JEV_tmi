"""Frozen feature training for nested source thresholds. Run from tmi."""
import sys, time, hashlib, os
from pathlib import Path
import numpy as np
import torch as t
import torch.nn.functional as F
import structured_base as b
from jacobian_subspace.matched_regularizers import norm
from jacobian_subspace.subspace import load
P=Path('private/runs')
D=Path('results/operating')
base=['R4','R0','R10','Weighted','R3m','Half']
seeds=[17,29,43]
def path(c,h,s,m):
    return P/f'{c}_{h}_{s}_{m}.npz'
def folds():
    return [(c,h) for h in [*b.centers,'outer'] for c in b.centers if h!=c]
def scale(x,tr,s,o,y):
    t.manual_seed(s)
    net=b.Net(x.shape[-1]).cuda()
    ratios=[]
    for i in np.random.default_rng(s).permutation(tr)[:192].reshape(3,64):
        a,v=net(x[i])
        w,z=b.pool(a,v)
        g=120*w*(v-z[:,None,None])
        ce=norm(F.binary_cross_entropy_with_logits(z+o[i],y[i]),net)
        ratios.append([float(norm(r,net)/ce) for r in
                       (g.var(-1,unbiased=False).mean(),g.square().mean())])
    l,r=np.mean(ratios,0)
    return .1*l/r
def probe(l,r,net,groups,e):
    u=list(net.parameters())
    a=t.autograd.grad(l,u,retain_graph=True)
    v=t.autograd.grad(r,u,retain_graph=True)
    out=[]
    for k,idx in enumerate(groups):
        x=t.cat([a[j].flatten() for j in idx])
        y=t.cat([v[j].flatten() for j in idx])
        out.append(t.stack([x.new_tensor(e+1),x.new_tensor(k),x.norm(),y.norm(),F.cosine_similarity(x,y,dim=0)]))
    return out
def fit(c,h,s,m,tr,te,x,edge,o,y,co,signature):
    f=path(c,h,s,m)
    key=hashlib.sha256(signature+tr.tobytes()+te.tobytes()+f.name.encode()+o.cpu().numpy().tobytes()).hexdigest()
    if f.exists():
        with np.load(f) as d:
            assert str(d['signature'])==key and np.array_equal(d['ids'],te) and np.isfinite(d['f']).all()
        return
    t.manual_seed(s)
    rng=np.random.default_rng(s)
    net=b.Net(x.size(-1)).cuda()
    opt=t.optim.AdamW(net.parameters(),lr=.00012,weight_decay=.02,fused=True)
    log=[]; diag=[]
    t.cuda.synchronize()
    start=time.time()
    t.cuda.reset_peak_memory_stats()
    for e in range(20):
        ids=rng.permutation(tr)
        for j in range(0,len(ids),64):
            i=ids[j:j+64]
            a,v=net(x[i])
            w,z=b.pool(a,v)
            if m=='R10':z=v.mean((1,2))
            score=z+o[i]
            loss=F.binary_cross_entropy_with_logits(score,y[i])
            if m=='R0':reg=0*z.mean()
            elif m=='R10':reg=.1*v.var(-1,unbiased=False).mean()
            elif m=='Weighted':reg=b.penalty(w,v,z,'weighted',edge[i],None)
            elif m=='Half':reg=.1*(120*w*(v-.5*z[:,None,None])).var(-1,unbiased=False).mean()
            elif m=='R3m':reg=co*(120*w*(v-z[:,None,None])).square().mean()
            else:
                reg=b.penalty(w,v,z,'fullvar',None,None)
                if m!='R4':
                    from .objectives import objective
                    loss,reg=objective(m,loss,reg,score,y[i],w,v,z,i)
            if h=='outer' and m=='R4' and e in (0,9,19):
                names=[n for n,_ in net.named_parameters()]
                groups=[range(len(names))]+[[k for k,n in enumerate(names) if n.startswith(q)] for q in ['value','att','proj']]
                diag.extend(probe(loss,reg,net,groups,e))
            opt.zero_grad(set_to_none=True)
            (loss+reg).backward()
            opt.step()
            log.append(t.stack([loss.detach(),reg.detach()]))
    log=t.stack(log).cpu().numpy()
    assert np.isfinite(log).all()
    net.eval()
    with t.no_grad():
        a,v=net(x[te])
        if m=='R10':a=t.zeros_like(a)
        w,z=b.pool(a,v)
        score=(z+o[te]).cpu().numpy()
        assert np.isfinite(score).all()
        dt=time.time()-start
        error=0.
        if h=='outer' and m in base:
            ww,vv,oo=load(m,s)
            error=np.max(abs(score-(oo+(ww*vv).sum((1,2)))[te]))
            assert error<1e-4,(f,error)
        tmp=f.with_suffix('.tmp.npz')
        np.savez(tmp,ids=te,off=o[te].cpu().numpy(),w=w.cpu().numpy(),v=v.cpu().numpy(),f=score,
                 log=log,diag=t.stack(diag).cpu().numpy() if diag else np.empty((0,5)),signature=key,
                 coef=co if m=='R3m' else .1,start=start,elapsed=dt,peak=t.cuda.max_memory_allocated()/2**20,
                 replay=error,gpu=os.environ['CUDA_VISIBLE_DEVICES'])
        tmp.replace(f)
        print(time.strftime('%T'),f.stem,round(dt,2),flush=True)
def run(worker,stage):
    assert len(b.y)==984 and b.y.sum()==303
    t.set_num_threads(1)
    files=['operating/train.py','structured_base.py','study.py','jev_interval.py','private/logs/hash']
    if stage!='base':files+=['operating/objectives.py']
    signature=b''.join(Path(f).read_bytes() for f in files)+b.y.tobytes()
    arms=base
    if stage!='base':
        from .objectives import arms,setup
        setup(b.groups)
    while t.cuda.mem_get_info()[0]<12*2**30:time.sleep(15)
    X=t.tensor(np.load('private/projectedA.npy'),device='cuda',dtype=t.float32)
    assert X.shape==(984,12,10,5120) and X.isfinite().all()
    y=t.tensor(b.y,dtype=t.float32,device='cuda')
    for j,(c,h) in enumerate(folds()):
        if j%2!=worker:continue
        tr,te,x,edge,o,*rest=b.split(X,c,h)
        assert np.array_equal(tr,np.flatnonzero((b.groups!=c)&(b.groups!=h)))
        assert np.array_equal(te,np.flatnonzero(b.groups==(c if h=='outer' else h)))
        for s in seeds:
            co=scale(x,tr,s,o,y) if 'R3m' in arms else .1
            for m in arms:fit(c,h,s,m,tr,te,x,edge,o,y,co,signature)
        del x,edge,rest
if __name__=='__main__':run(int(sys.argv[1]),sys.argv[2])
