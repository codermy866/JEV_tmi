"""Replay outer-fitted models, then perturb only the graph at inference."""
from .train import b,t,np,F,time,sys,seeds,D,P,forward,topology
from .select import load,scalar,pd
from sampling_stats import W,interval,adjust
from .analyze import avg,loss
from pathlib import Path

def run(worker):
    t.set_num_threads(1)
    while t.cuda.mem_get_info()[0]<14*2**30:time.sleep(10)
    X=t.tensor(np.load('private/projectedA.npy'),device='cuda',dtype=t.float32)
    y=t.tensor(b.y,dtype=t.float32,device='cuda')
    for j,c in enumerate(b.centers):
        if j%2!=worker:continue
        tr,val,x,_,o,*rest=b.split(X,c,'outer')
        for m in ['Site','Path']:
            k=topology(m,'cuda')
            for seed in seeds:
                index,ref,off,_=load(m,c,'outer',seed)
                assert np.array_equal(index,val)
                rng=np.random.default_rng(seed)
                t.manual_seed(seed)
                net=b.Net(x.size(-1)).cuda()
                opt=t.optim.AdamW(net.parameters(),lr=.00012,weight_decay=.02,fused=True)
                for ep in range(20):
                    order=rng.permutation(tr)
                    for p in range(0,len(tr),64):
                        i=order[p:p+64]
                        a,v=forward(net,x[i],k)
                        w,z=b.pool(a,v)
                        loss=F.binary_cross_entropy_with_logits(z+o[i],y[i])+b.penalty(w,v,z,'fullvar',None,None)
                        opt.zero_grad(set_to_none=True)
                        loss.backward()
                        opt.step()
                net.eval()
                with t.no_grad():
                    g=t.Generator().manual_seed(501)
                    def pred(K):
                        a,v=forward(net,x[val],K)
                        return (b.pool(a,v)[1]+o[val]).cpu().numpy()
                    f=pred(k)
                    assert abs(f-ref).max()<1e-5
                    idx=t.arange(120).reshape(12,10).flip(1).flatten()
                    rev=pred(k[idx][:,idx])
                    assert abs(rev-f).max()<1e-5
                    random=[]
                    for r in range(20):
                        idx=t.randperm(120,generator=g) if m=='Site' else (t.rand(12,10,generator=g).argsort(1)+10*t.arange(12)[:,None]).flatten()
                        random.append(pred(k[idx][:,idx]))
                    dest=P/f'graph_{c}_{m}_{seed}.npz'
                    np.savez(dest,ids=val,true=f,without=pred(None),random=random,err=abs(ref-f).max(),reverse=abs(rev-f).max())
                    print(dest.stem,abs(ref-f).max(),flush=True)
        del x,rest

def stats():
    rows=[];tests=[]
    for m in ['Site','Path']:
        means={k:[] for k in ['auc','nll']}
        for c,w in W.items():
            y=b.y[b.groups==c].astype(int)
            p=y==1
            values=[]
            for s in seeds:
                with np.load(P/f'graph_{c}_{m}_{s}.npz') as a:
                    assert np.array_equal(a['ids'],np.flatnonzero(b.groups==c))
                    metrics={}
                    for k in ['true','without','random']:
                        f=np.atleast_2d(a[k]).astype(float)
                        aucs=np.array([scalar(y,q)['auc'] for q in f])
                        loss=np.logaddexp(0,f*(1-2*y)).mean(0)
                        delta=f[:,p,None]-f[:,None,~p]
                        metrics[k]=(((delta>0)+.5*(delta==0)).mean(0),loss)
                        rows.append(dict(method=m,center=c,seed=s,mode=k,auc=aucs.mean(),nll=loss.mean(),replay=float(a['err']),reverse=float(a['reverse'])))
                    values.append(tuple(metrics['true'][j]-metrics['random'][j] for j in [0,1]))
            mat=np.mean([x[0] for x in values],axis=0)
            nll=np.mean([x[1] for x in values],axis=0)
            ww=np.vstack([np.ones(len(y)),w])
            means['auc'].append(((ww[:,p]@mat)*ww[:,~p]).sum(1)/(p.sum()*(~p).sum()))
            means['nll'].append(ww@nll/len(nll))
        for metric,u in means.items():
            z=np.mean(u,axis=0)
            tests.append(dict(method=m,metric=metric,difference=z[0],**interval(z[1:])))
    pd.DataFrame(rows).to_csv(D/'graph_intervention.csv',index=False)
    adjust(pd.DataFrame(tests)).to_csv(D/'graph_paired.csv',index=False)
if __name__=='__main__':
    if sys.argv[1]=='stats':stats()
    else:run(int(sys.argv[1]))
