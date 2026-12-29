"""Outer-only deterministic replay for raw feature subsampling."""
from .train import t,b,np,D,seeds,F,Path,P
from .eval import design,read,threshold,pd
from .projection import construct,apply
import time
def replay(x,o,tr,s,y):
    t.manual_seed(s)
    rng=np.random.default_rng(s)
    net=b.Net(x.size(-1)).cuda()
    opt=t.optim.AdamW(net.parameters(),lr=.00012,weight_decay=.02,fused=True)
    for e in range(20):
        ids=rng.permutation(tr)
        for j in range(0,len(ids),64):
            i=ids[j:j+64]
            a,v=net(x[i])
            w,z=b.pool(a,v)
            loss=F.binary_cross_entropy_with_logits(z+o[i],y[i])+b.penalty(w,v,z,'fullvar',None,None)
            opt.zero_grad(set_to_none=True)
            loss.backward()
            opt.step()
    return net.eval()
@t.no_grad()
def sample(net,x,o,params,mask):
    # [patient, draw, frame]. Recompute correction on exactly the retained frames.
    n,k,_=mask.shape
    ids=t.tensor(np.flatnonzero(mask.ravel())%120,device=x.device).reshape(n,k,60)
    flat=x.flatten(1,2)
    out=[]
    for i in range(0,n,16):
        sub=flat[i:i+16]
        idx=ids[i:i+16]
        xx=sub[t.arange(len(sub),device=x.device)[:,None,None],idx].reshape(-1,12,5,x.shape[-1])
        w,v=net(apply(xx,params))
        out.append(b.pool(w,v)[1].reshape(-1,k)+o[i:i+16,None])
    return t.cat(out).cpu().numpy()
def run():
    t.set_num_threads(1)
    while t.cuda.mem_get_info()[0]<16*2**30:time.sleep(15)
    X=t.tensor(np.load('private/projectedA.npy'),device='cuda',dtype=t.float32)
    y=t.tensor(b.y,dtype=t.float32,device='cuda')
    rows=[]
    for c in b.centers:
        tr,te,x,_,o,*_=b.split(X,c,'outer')
        pp=construct(x.mean((1,2))[tr].double(),b.y[tr],b.groups[tr],'Oblique')
        params=[r.float() for r in pp[:3]]+[pp[3]]
        corrected=apply(x,params)
        for s in seeds:
            start=time.time()
            net=replay(corrected,o,tr,s,y)
            ids,w,v,off,f,_=read(c,'outer',s,'Oblique')
            assert np.array_equal(ids,te)
            with t.no_grad():
                r=(b.pool(*net(corrected[te]))[1]+o[te]).cpu().numpy()
            err=abs(r-f).max()
            assert err<1e-5
            src=[read(c,h,s,'Oblique') for h in b.centers if h!=c]
            cut=threshold(np.concatenate([a[4] for a in src]),np.concatenate([b.y[a[0]] for a in src]),.9)
            label=b.y[te].astype(int)
            pos=label==1
            for kind in ['random','window','gap','shift']:
                mask=design(kind)[te,:32]
                u=mask@np.stack([w,w*v],-1).reshape(len(te),120,2)
                head=off[:,None]+u[:,:,1]/u[:,:,0]
                real=sample(net,x[te],o[te],params,mask)
                assert np.isfinite(real).all()
                loss=lambda z:np.logaddexp(0,(1-2*label[:,None])*z)
                for name,a in [('head',head),('recomputed',real)]:
                    rows.append(dict(center=c,seed=s,kind=kind,stage=name,replay=err,
                                     change=np.abs(a-head).mean(),mae=np.abs(a-f[:,None]).mean(),
                                     flip=((a>=cut)!=(f[:,None]>=cut)).mean(),
                                     se=(a[pos]>=cut).mean(),sp=(a[~pos]<cut).mean(),
                                     H=(loss(a)-loss(f[:,None])).clip(0).mean()))
            print(c,s,round(time.time()-start,2),err,flush=True)
        del x,corrected
    pd.DataFrame(rows).to_csv(D/'remask.csv',index=False)
if __name__=='__main__':run()
