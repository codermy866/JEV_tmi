import time,sys,os,hashlib
from pathlib import Path
import numpy as np
import torch as t
from torch.nn import functional as F
import structured_base as b
from .models import topology,forward,source_data,spatial,arms
from operating.train import folds,seeds
P=Path('private/exp')
D=Path('results/site_transfer')
history=['R4','R0','Weighted','Half','R3m','Oblique']
def path(m,c,h,s):
    return (Path('private/past') if m in history else P)/f'{c}_{h}_{s}_{m}.npz'

def fit(x,off,y,tr,val,c,h,s,m,common,code):
    file=path(m,c,h,s)
    version=hashlib.sha256(code+tr.tobytes()+val.tobytes()+file.name.encode()+off[tr].cpu().numpy().tobytes()).hexdigest()
    if file.exists():
        with np.load(file) as f:
            assert str(f['version'])==version and np.array_equal(f['ids'],val) and np.isfinite(f['f']).all()
        return
    t.manual_seed(s)
    rng=np.random.default_rng(s)
    gen=t.Generator(device='cuda').manual_seed(7001+s)
    means,labels,delta=common
    K=topology(m,'cuda') if m in spatial else None
    alpha={'Prior':1,'Shrink':.5,'SitePrior':1,'PathPrior':1}.get(m,0)
    if m=='Gate':
        from .gate import Gate
        net=Gate(x.shape[-1]).cuda()
    else:net=b.Net(x.shape[-1]).cuda()
    opt=t.optim.AdamW(net.parameters(),lr=.00012,weight_decay=.02,fused=True)
    log=[]
    t.cuda.synchronize()
    start=time.time()
    t.cuda.reset_peak_memory_stats()
    for e in range(20):
        order=rng.permutation(tr)
        for j in range(0,len(order),64):
            i=order[j:j+64]
            translation=None
            if m=='Counter':
                other=t.randint(len(means),(len(i),),generator=gen,device='cuda')
                translation=.5*(means[other]-means[labels[i]])
            if m=='Gate':a,v=net(x[i])
            else:a,v=forward(net,x[i],K,translation)
            w,z=b.pool(a,v)
            pred=z+off[i]
            if alpha:pred=pred+alpha*delta[labels[i]]
            loss=F.binary_cross_entropy_with_logits(pred,y[i])
            reg=0*z.mean() if m=='SiteOnly' else b.penalty(w,v,z,'fullvar',None,None)
            opt.zero_grad(set_to_none=True)
            (loss+reg).backward()
            opt.step()
            log.append(t.stack([loss.detach(),reg.detach()]))
    net.eval()
    with t.no_grad():
        if m=='Gate':a,v=net(x[val])
        else:a,v=forward(net,x[val],K)
        w,z=b.pool(a,v)
        pred=(z+off[val]).cpu().numpy()
    log=t.stack(log).cpu().numpy()
    assert np.isfinite(pred).all() and np.isfinite(log).all() and t.isfinite(w).all()
    elapsed=time.time()-start
    tmp=file.with_suffix('.tmp.npz')
    np.savez(tmp,ids=val,w=w.cpu().numpy(),v=v.cpu().numpy(),f=pred,off=off[val].cpu().numpy(),
             version=version,log=log,gpu=os.environ['CUDA_VISIBLE_DEVICES'],elapsed=elapsed,
             parameters=sum(p.numel() for p in net.parameters()),peak=t.cuda.max_memory_allocated()/2**20)
    tmp.replace(file)
    print(time.strftime('%T'),file.stem,round(elapsed,2),flush=True)

def run(worker,stage,kind):
    t.set_num_threads(1)
    assert len(b.y)==984 and sum(b.y)==303 and len(b.centers)==5
    while t.cuda.mem_get_info()[0]<14*2**30:time.sleep(10)
    files=['site_transfer/train.py','site_transfer/models.py','structured_base.py','jev_interval.py','study.py','private/logs/hash']
    methods=arms
    if kind=='gate':
        files.append('site_transfer/gate.py')
        methods=['Gate']
    if stage=='outer':
        assert (D/'locked.csv').exists()
    code=b''.join(Path(f).read_bytes() for f in files)+b.y.tobytes()
    X=t.tensor(np.load('private/projectedA.npy'),dtype=t.float32,device='cuda')
    assert X.shape==(984,12,10,5120) and X.isfinite().all()
    y=t.tensor(b.y,dtype=t.float32,device='cuda')
    for j,(c,h) in enumerate(folds()):
        if (h=='outer')!=(stage=='outer') or j%2!=worker:continue
        tr,val,x,edge,off,*rest=b.split(X,c,h)
        assert np.array_equal(tr,np.flatnonzero((b.groups!=c)&(b.groups!=h)))
        assert np.array_equal(val,np.flatnonzero(b.groups==(c if h=='outer' else h)))
        mu=x.mean((1,2))[tr]
        means,label,d=source_data(mu,b.groups[tr],b.y[tr])
        labels=t.full((len(X),),-1,dtype=t.long,device='cuda')
        labels[tr]=t.as_tensor(label,device='cuda')
        common=means,labels,t.tensor(d,device='cuda',dtype=t.float32)
        for s in seeds:
            for m in methods:fit(x,off,y,tr,val,c,h,s,m,common,code)
        del x,edge,rest
if __name__=='__main__':run(int(sys.argv[1]),sys.argv[2],sys.argv[3])
