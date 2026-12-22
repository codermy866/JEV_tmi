"""Run from tmi with structured_base's original environment. No labels used in mask construction."""
import sys, json, itertools, os
from pathlib import Path
import numpy as np
import torch as t
from torch.nn import functional as F
from sklearn.metrics import roc_auc_score, average_precision_score
from scipy.special import expit
from scipy.optimize import minimize_scalar
import pandas as pd

ROOT = Path("private/site_budget_v1")
OUT = Path("results/site_budget_v1")
MODELS = ('fullvar','fv50','weighted','ABMIL','uniform','uniform_reg','site','mc','regroup','exact')
SEEDS = (17,29,43)
POLICIES=('raw','avg','guard','matched')
LAMBDA = .1

def indices(k, device):
    return t.tensor(list(itertools.combinations(range(10),k)), device=device)

def readout(m,a,v):
    if m in MODELS[:4]:
        return (a.flatten(1).softmax(1)*v.flatten(1)).sum(1)
    if m.startswith('uniform'):
        return v.mean((1,2))
    return (a.softmax(-1)*v).sum(-1).mean(1)

def moments(a,v,ix):
    # Each site draws independently. Enumerate within-site outcomes, never their Cartesian product.
    subset = (a[...,ix].softmax(-1)*v[...,ix]).sum(-1)
    full = (a.softmax(-1)*v).sum(-1)
    bias = (subset.mean(-1)-full).mean(-1)
    variance = subset.var(-1,unbiased=False).sum(-1)/a.shape[1]**2
    return bias,variance

def regularizer(m,a,v,ix,rng):
    if m=='uniform_reg':
        return LAMBDA*v.var(-1,unbiased=False).mean()
    if m=='mc':
        sub=t.rand(a.shape,device=a.device,generator=rng).argsort(-1)[...,:5]
        d=readout(m,a.gather(2,sub),v.gather(2,sub))-readout(m,a,v)
        return 108*LAMBDA*d.square().mean()
    if m in ('exact','regroup'):
        b,var=moments(a,v,ix)
        return 108*LAMBDA*(b.square()+var).mean()
    return v.new_zeros(())

def train_fold(base,data,c,h,seed,m):
    dest=ROOT/f'{c}_{h}_{seed}_{m}.npz'
    if dest.exists():
        with np.load(dest) as f:
            assert np.array_equal(f['ids'],data[1]) and np.isfinite(f['scores']).all()
        return
    tr,te,x,edge,b=data[:5]
    device=x.device
    rng=np.random.default_rng(seed)
    t.manual_seed(seed)
    g=t.Generator(device=device).manual_seed(seed+612)
    net=base.Scan(5120,m).to(device)
    opt=t.optim.AdamW(net.parameters(),lr=.00012,weight_decay=.02,fused=device.type=='cuda')
    y=t.tensor(base.y,dtype=t.float32,device=device)
    ix=indices(5,device)
    perm=t.randperm(120,generator=g,device=device)
    for epoch in range(20):
        order=rng.permutation(tr)
        for j in range(0,len(tr),64):
            i=order[j:j+64]
            a,v=net(x[i])
            if m=='regroup':
                a,v=[q.flatten(1)[:,perm].reshape_as(q) for q in (a,v)]
            z=readout(m,a,v)
            if m in MODELS[:4]:
                w,_=base.pool(a,v)
                reg=base.penalty(w,v,z,'weighted' if m=='weighted' else 'fullvar',edge[i],None)
                reg=reg*{'ABMIL':0,'fv50':5}.get(m,1)
            else:
                reg=regularizer(m,a,v,ix,g)
            loss=F.binary_cross_entropy_with_logits(b[i]+z,y[i])+reg
            opt.zero_grad(set_to_none=True)
            loss.backward()
            opt.step()
    net.eval()
    with t.no_grad():
        a,v=net(x[te])
        scores=[]
        # Missing scans in original physical groups even for the random grouping control.
        for mask in tests():
            aa=a.masked_fill(~t.as_tensor(mask,device=device),-t.inf)
            vv=v
            if m=='regroup':
                aa,vv=[q.flatten(1)[:,perm].reshape_as(q) for q in (aa,vv)]
                # Empty pseudo-sites have zero mass. Average over remaining groups.
                nonempty=aa.isfinite().any(-1)
                w=aa.masked_fill(~nonempty[...,None],0).softmax(-1)
                z=((w*vv).sum(-1)*nonempty).sum(-1)/nonempty.sum(-1)
            elif m.startswith('uniform'):
                z=(v*aa.isfinite()).sum((1,2))/mask.sum()
            else:
                z=readout(m,aa,vv)
            scores.append(z.cpu().numpy())
    scores=np.array(scores,dtype=float)
    assert np.isfinite(scores).all()
    tmp=dest.with_suffix('.tmp.npz')
    np.savez(tmp,ids=te,b=b[te].cpu().numpy(),scores=scores)
    tmp.replace(dest)
    print(c,h,seed,m,flush=True)

def tests():
    yield np.ones((12,10),bool)
    for j in (0,1):
        yield np.tile(np.arange(10)%2==j,(12,1))
    for j in range(8):
        yield np.tile((np.arange(10)<j)|(np.arange(10)>=j+3),(12,1))
    rng=np.random.default_rng(4021)
    for _ in range(32):
        yield rng.random((12,10)).argsort(1)<5

def read(base,c,h,s,m):
    with np.load(ROOT/f'{c}_{h}_{s}_{m}.npz') as f:
        i=f['ids']
        assert np.array_equal(i,np.flatnonzero(base.groups==(c if h=='outer' else h)))
        return np.asarray(base.y)[i],f['b'].astype(float),f['scores']

def nll(y,s):
    return np.logaddexp(0,(1-2*y.astype(float))*s).mean(-1)

def optimize(folds,robust):
    def objective(alpha):
        delta=np.array([nll(y,b+alpha*r[0])-nll(y,b) for y,b,r in folds])
        return float((delta.mean()+delta.max())/2 if robust else delta.mean())
    res=minimize_scalar(objective,bounds=(0,2),method='bounded')
    assert res.success
    return float(min([0.,1.,2.,res.x],key=objective))

def run(base,worker,stage):
    X=base.loadX()
    assert len(base.y)==984 and sum(base.y)==303 and len(base.centers)==5
    for c in list(base.centers)[worker::2]:
        lock=ROOT/f'{c}.json'
        if stage=='outer':
            assert lock.exists()
            plan=json.loads(lock.read_text())
            methods=plan['outer']
            held=['outer']
        else:
            held=[h for h in base.centers if h!=c]
            methods=MODELS
        for h in held:
            data=base.split(X,c,h)
            for seed in SEEDS:
                for m in methods:
                    train_fold(base,data,c,h,seed,m)
            del data
        if stage=='inner':
            plan={'alpha':{},'outer':list(MODELS)}
            for m in MODELS:
                for seed in SEEDS:
                    folds=[read(base,c,h,seed,m) for h in held]
                    ref=np.array([read(base,c,h,seed,'fullvar')[2][0].std() for h in held])
                    sd=np.array([r[0].std() for _,_,r in folds])
                    match=float(sd@ref/max(sd@sd,1e-12))
                    plan['alpha'][f'{m}_{seed}']=[1.,optimize(folds,False),optimize(folds,True),match]
            tmp=lock.with_suffix('.tmp')
            tmp.write_text(json.dumps(plan,sort_keys=True))
            tmp.replace(lock)

def bootstrap(y,stack,stress,draws=2000):
    # Stack [methods,seeds,patients]. Same resampling across methods and seeds.
    pos,neg=np.flatnonzero(y==1),np.flatnonzero(y==0)
    rng=np.random.default_rng(721+len(y))
    def weights(n):
        return rng.multinomial(n,np.ones(n)/n,size=draws)/n
    wp,wn=weights(len(pos)),weights(len(neg))
    result=[]
    for seed_scores,stress_loss in zip(stack,stress):
        diff=seed_scores[:,pos,None]-seed_scores[:,None,neg]
        C=((diff>0)+.5*(diff==0)).mean(0)
        ll=np.logaddexp(0,(1-2*y.astype(float))*seed_scores).mean(0)
        auc=((wp@C)*wn).sum(1)
        logloss=(wp@ll[pos]*len(pos)+wn@ll[neg]*len(neg))/len(y)
        mask=stress_loss.mean(0)
        maskloss=(wp@mask[pos]*len(pos)+wn@mask[neg]*len(neg))/len(y)
        result.append(np.stack((auc,logloss,maskloss)))
    return np.array(result)

def report(base,draws=2000):
    rows=[]
    samples=[]
    names=['prior']+[m+'_'+p for m in MODELS for p in POLICIES]
    for c in base.centers:
        plan=json.loads((ROOT/f'{c}.json').read_text())
        preds={k:[] for k in names}
        stress={k:[] for k in names}
        for seed in SEEDS:
            y,b,_=read(base,c,'outer',seed,'fullvar')
            for name in names:
                if name=='prior':
                    r=np.zeros((43,len(y)))
                    alpha=0.
                else:
                    m,p=name.rsplit('_',1)
                    y1,b1,r=read(base,c,'outer',seed,m)
                    np.testing.assert_array_equal(y1,y)
                    np.testing.assert_allclose(b1,b)
                    alpha=plan['alpha'][f'{m}_{seed}'][POLICIES.index(p)]
                s=b+alpha*r
                clean=s[0]
                preds[name].append(clean)
                stress[name].append(np.logaddexp(0,(1-2*y.astype(float))*s[11:]).mean(0))
                row=dict(center=c,seed=seed,method=name,alpha=alpha,
                         auc=roc_auc_score(y,clean),ap=average_precision_score(y,clean),
                         brier=np.mean((expit(clean)-y)**2),nll=nll(y,clean),
                         excess=nll(y,clean)-nll(y,b),sd=clean.std(),
                         oct_sd=(clean-b).std())
                for label,sub in [('stride',s[1:3]),('block',s[3:11]),('half',s[11:])]:
                    row[label+'_flip']=((sub>=0)!=(clean>=0)).mean()
                    row[label+'_relative']=np.sqrt(np.mean((sub-clean)**2))/row['oct_sd'] if row['oct_sd']>1e-8 else np.nan
                    row[label+'_nll']=nll(y,sub).mean()
                rows.append(row)
        samples.append(bootstrap(y,np.array(list(preds.values())),np.array(list(stress.values())),draws))
    df=pd.DataFrame(rows)
    df.to_csv(OUT/'detail.csv',index=False)
    by=df.groupby(['method','center']).mean(numeric_only=True).drop(columns='seed')
    by.to_csv(OUT/'centers.csv')
    summary=by.groupby(level=0).mean()
    summary['worst_auc']=by.auc.groupby(level=0).min()
    summary['worst_excess']=by.excess.groupby(level=0).max()
    summary.to_csv(OUT/'summary.csv')
    boot=np.mean(samples,axis=0)
    tests=[]
    for m,ref,metric in [('exact_raw','fullvar_raw','auc'),('exact_raw','uniform_reg_raw','auc'),
                         ('exact_raw','mc_raw','auc'),('exact_raw','regroup_raw','auc'),
                         ('exact_guard','exact_avg','nll'),('fullvar_guard','fullvar_avg','nll'),
                         ('exact_guard','fullvar_raw','auc'),('exact_guard','fullvar_raw','nll'),
                         ('exact_matched','fullvar_raw','half_nll'),
                         ('exact_matched','uniform_reg_matched','half_nll'),
                         ('exact_matched','site_matched','half_nll'),
                         ('exact_matched','mc_matched','half_nll')]:
        d=(boot[names.index(m)]-boot[names.index(ref)])[['auc','nll','half_nll'].index(metric)]
        lo,hi=np.quantile(d,[.025,.975])
        tests.append(dict(method=m,ref=ref,metric=metric,delta=summary.loc[m,metric]-summary.loc[ref,metric],
                          low=lo,high=hi,p=min(1.,2*(1+min(sum(d<=0),sum(d>=0)))/(1+len(d)))))
    stats=pd.DataFrame(tests).sort_values('p')
    stats['holm']=np.minimum(1,np.maximum.accumulate(stats.p.values*np.arange(len(stats),0,-1)))
    stats.to_csv(OUT/'paired.csv',index=False)
    print(summary[['auc','worst_auc','nll','worst_excess','half_relative']])
    (OUT/'COMPLETE').write_text(f'{len(rows)} evaluations; {draws} stratified bootstrap draws\n')

def check():
    t.manual_seed(7)
    a=t.randn(2,3,4,dtype=t.float64,requires_grad=True)
    v=t.randn_like(a,requires_grad=True)
    ix=t.tensor(list(itertools.combinations(range(4),2)))
    b,var=moments(a,v,ix)
    all_ix=t.stack([ix[list(j)] for j in itertools.product(range(6),repeat=3)])
    def sub(x):
        return x[:,None].expand(-1,len(all_ix),-1,-1).gather(3,all_ix[None].expand(len(x),-1,-1,-1))
    brute=((sub(a).softmax(-1)*sub(v)).sum(-1).mean(-1)-readout('site',a,v)[:,None]).square().mean()
    exact=(b.square()+var).mean()
    t.testing.assert_close(brute,exact)
    for g,h in zip(t.autograd.grad(brute,(a,v)),t.autograd.grad(exact,(a,v))):
        t.testing.assert_close(g,h)
    v=t.randn(3,12,10,dtype=t.float64)
    b,var=moments(t.zeros_like(v),v,indices(5,'cpu'))
    t.testing.assert_close(108*(b.square()+var),v.var(-1,unbiased=False).mean(1))
    assert len(list(tests()))==43
    print('PASS: exact bias, variance, gradients, uniform limit, mask count')

if __name__=='__main__':
    os.umask(0o077)
    ROOT.mkdir(parents=True,exist_ok=True)
    OUT.mkdir(parents=True,exist_ok=True)
    mode=sys.argv[1]
    if mode=='check':
        check()
    else:
        import structured_base as base
        if mode=='report':
            report(base)
        elif mode in ('inner','outer'):
            t.backends.cuda.matmul.allow_tf32=False
            run(base,int(sys.argv[2]),mode)
        else:
            raise ValueError(mode)
