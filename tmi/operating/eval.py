"""Source-restricted operating policies and outer estimates. No training here."""
import json
from collections import defaultdict
from .train import b,np,base,P,D,seeds,path,sys,Path
from .projection import arms
from native_stats import scalar
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_curve
from jacobian_subspace.certificates import maxima
from scipy.special import expit
import pandas as pd
from decision_data import masks
from functools import lru_cache

@lru_cache(None)
def design(what):
    return masks(5,what,128,device='cpu').permute(1,0,2,3).reshape(984,128,120).numpy()

def read(c,h,s,m):
    with np.load(path(c,h,s,m)) as a:
        d=dict(a)
    ids=d['ids']
    assert np.array_equal(ids,np.flatnonzero(b.groups==(c if h=='outer' else h)))
    assert all(np.isfinite(d[k]).all() for k in ['v','w','off','f','log','diag'])
    assert d['w'].min()>0 and d['v'].shape==(len(ids),12,10)
    w,v,o=d['w'].astype(float),d['v'].astype(float),d['off'].astype(float)
    w/=w.sum((1,2),keepdims=True)
    f=o+(w*v).sum((1,2))
    np.testing.assert_allclose(f,d['f'],atol=1e-5)
    return ids,w,v,o,f,d

def threshold(f,y,sens):
    p=np.sort(f[y==1])
    return p[int(np.floor(len(p)*(1-sens)+1e-8))]

def opp(y,f,cut):
    pos=y==1
    return dict(se=(f[pos]>=cut).mean(),sp=(f[~pos]<cut).mean())

def metrics(f,o,y):
    # Outer ROC threshold is not stored or used for inference.
    fp,tp,_=roc_curve(y,f,drop_intermediate=False)
    a=scalar(y,f)
    z=f-o
    p=y==1
    a.update(roc_sp90=1-fp[tp>=.90][0],pos10=np.quantile(f[p],.1),pos50=np.median(f[p]),
             neg50=np.median(f[~p]),p_clin=o[p].mean(),n_clin=o[~p].mean(),
             p_oct=z[p].mean(),n_oct=z[~p].mean(),mid=.5*(z[p].mean()+z[~p].mean()),
             separation=z[p].mean()-z[~p].mean(),sd=z.std())
    return a

def stable(w,v,o,cut,f):
    u=w*(v+(o-cut)[:,None,None])
    mx=maxima(u)
    eps=1e-12*(1+np.abs(u).sum((1,2)))
    return {k:(f<cut)&(a<-eps) for k,a in mx.items()}

def collect(methods,suffix,folder):
    logs=[]; stat=[]; operating=[]; conflict=[]; maskscores=[]; calibration=[]; params=[]
    for m in methods:
        records=defaultdict(list)
        for c in b.centers:
            for s in seeds:
                key=dict(method=m,center=c,seed=s)
                chunks=[]
                for h in [q for q in b.centers if q!=c]+['outer']:
                    ids,w,v,o,f,d=read(c,h,s,m)
                    pre={**key,'held':h}
                    logs.append(dict(**pre,gpu=int(d['gpu']),seconds=float(d['elapsed']),peakMB=float(d['peak']),
                                    max_replay_error=float(d['replay']),ce=d['log'][:,0].mean(),
                                    aux=d['log'][:,1].mean(),n=len(ids),steps=len(d['log'])))
                    if m in arms and s==17:
                        params.append(dict(**pre,**json.loads((P/f'{c}_{h}_{m}.json').read_text())))
                    if h!='outer':
                        chunks.append((ids,o,f))
                for (e,group),vals in pd.DataFrame(d['diag'],columns=['epoch','group','ce','reg','cos']).groupby(['epoch','group']):
                    conflict.append(dict(**key,epoch=e,group=['all','value','attention','projection'][int(group)],
                                         cosine=vals['cos'].mean(),conflict=(vals['cos']<0).mean(),ce=vals.ce.mean(),reg=vals.reg.mean()))
                idx,off,x=[np.concatenate(a) for a in zip(*chunks)]
                assert np.array_equal(np.sort(idx),np.flatnonzero(b.groups!=c))
                assert not np.intersect1d(idx,ids).size
                y=b.y[ids].astype(int); lab=b.y[idx].astype(int); p=y==1
                if m=='Prior':
                    raise ValueError('use clinical row from calibration')
                stat.append(dict(**key,**metrics(f,o,y)))
                cuts={**{'zero':0.},**{f'S{k}':threshold(x,lab,k/100) for k in [80,90,95]},
                      'min90':min(threshold(f0,b.y[id0],.9) for id0,_,f0 in chunks)}
                for pol,cut in cuts.items():
                    stable_neg=stable(w,v,o,cut,f)
                    source=opp(lab,x,cut)
                    pred=opp(y,f,cut)
                    assert abs(stable_neg['full'][p].mean()-(1-pred['se']))<1e-6
                    if pol.startswith('S'):assert source['se']+1e-10>=int(pol[1:])/100
                    operating.append(dict(**key,policy=pol,cut=cut,source_se=source['se'],source_sp=source['sp'],
                                          **pred,stableFN=stable_neg['random'][p].mean(),fn=1-pred['se'],
                                          gap_FN=stable_neg['gap'][p].mean(),window_FN=stable_neg['window'][p].mean(),
                                          site_FN=stable_neg['site'][p].mean()))
                    if pol in ['S90','zero']:
                        records[pol+'_positive'].append((s,ids,(f>=cut).astype(float)))
                        records[pol+'_stable'].append((s,ids,stable_neg['random'].astype(float)))
                designs=[('Platt',x[:,None],f[:,None]),('Split',np.c_[off,x-off],np.c_[o,f-o]),
                         ('Clinical',off[:,None],o[:,None])]
                for label,u,test in designs:
                    lr=LogisticRegression(C=1,max_iter=2000).fit(u,lab)
                    fitted=lr.decision_function(u)
                    z=lr.decision_function(test)
                    cut=threshold(fitted,lab,.90)
                    v0=scalar(y,z)
                    calibration.append(dict(**key,policy=label,coef1=lr.coef_[0,0],
                                            coef2=lr.coef_[0,-1] if label=='Split' else 0,intercept=lr.intercept_[0],
                                            cut=cut,**v0,**opp(y,z,cut)))
                    records[label].append((s,ids,z))
                records['f'].append((s,ids,f))
                records['oct'].append((s,ids,f-o))
                for kind in ['random','window','gap','shift']:
                    mask=design(kind)[ids]
                    sub=mask@np.stack([w,w*v],-1).reshape(len(ids),120,2)
                    sub=o[:,None]+sub[:,:,1]/sub[:,:,0]
                    loss=lambda x:np.logaddexp(0,(1-2*y[:,None])*x)
                    harm=(loss(sub)-loss(f[:,None])).clip(0).mean(1)
                    cut=cuts['S90']
                    flip=((sub>=cut)!=(f[:,None]>=cut)).mean(1)
                    maskscores.append(dict(**key,kind=kind,flip=flip.mean(),H=harm.mean(),
                                       se=(sub[p]>=cut).mean(),sp=(sub[~p]<cut).mean(),mae=abs(sub-f[:,None]).mean()))
                    if kind=='random':
                        records['H'].append((s,ids,harm))
                        records['flip'].append((s,ids,flip))
        out={}
        for k,items in records.items():
            mat=np.full((3,984),np.nan)
            for s,idx,z in items:
                assert np.isnan(mat[seeds.index(s),idx]).all()
                mat[seeds.index(s),idx]=z
            assert np.isfinite(mat).all()
            out[k]=mat
        np.savez(P/f'stats_{m}.npz',**out)
        print(m,flush=True)
    def save(a,name):
        if len(a):pd.DataFrame(a).to_csv(folder/(name+'.csv'),index=False)
    for a,name in [(logs,'manifest'),(stat,'detail'),(operating,'thresholds'),(maskscores,'masks'),
                   (calibration,'calibration'),(params,'geometry'),(conflict,'gradients')]:save(a,name)
    for a,name,keys in [(stat,'overall',['method']),(operating,'policies',['method','policy']),
                        (calibration,'calibrated',['method','policy']),(maskscores,'retention',['method','kind'])]:
        pd.DataFrame(a).drop(columns='seed').groupby(keys).mean(numeric_only=True).to_csv(folder/(name+'.csv'))
    print(len(logs),'fits checked')

if __name__=='__main__':
    stage=sys.argv[1]
    methods=base if stage=='base' else base+arms
    folder=D if stage=='all' else Path('private/logs')
    collect(methods,stage,folder)
