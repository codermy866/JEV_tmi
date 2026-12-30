"""Refit logistic scaling in each paired draw. Exploratory check, trained logits fixed."""
from .select import D,np,pd,b,seeds,source,load
from sampling_stats import W,interval,adjust
import torch as t

def run():
    def cuda(x):return t.as_tensor(x,device='cuda',dtype=t.float64)
    ck=pd.read_csv(D/'calibration_detail.csv').query("stage=='platt'").set_index(['m','center','seed'])
    models=['Risk','R4','Weighted','Oblique','Prior','Counter','Placebo']
    draws={m:np.zeros((2,10001)) for m in models}
    trace=[]
    for c in b.centers:
        weights=np.column_stack([W[h] for h in b.centers if h!=c])
        w=cuda(np.vstack([np.ones(weights.shape[1]),weights]))
        out=cuda(np.vstack([np.ones(W[c].shape[1]),W[c]]))
        for m in models:
            for s in seeds:
                k,score,_=source(m,c,s)
                i,f,_,_=load(m,c,'outer',s)
                x=cuda(score)
                y=cuda(b.y[k])
                r=ck.loc[m,c,s]
                slope=w.new_full((len(w),),r.slope)
                bias=w.new_full((len(w),),r.offset)
                for iteration in range(12):
                    p=t.sigmoid(slope[:,None]*x+bias[:,None])
                    h=w*(p*(1-p))
                    g=w*(p-y)
                    a=h@(x*x)+1
                    d=h.sum(1)
                    cross=h@x
                    gx=g@x+slope
                    gy=g.sum(1)
                    err=t.maximum(gx.abs(),gy.abs()).max().item()
                    if err<1e-6:break
                    det=a*d-cross*cross
                    slope-=(gx*d-gy*cross)/det
                    bias-=(gy*a-gx*cross)/det
                assert err<1e-6,(c,m,s,err)
                z=slope[:,None]*cuda(f)+bias[:,None]
                yo=cuda(b.y[i])
                losses=t.stack([(out*t.nn.functional.softplus(z*(1-2*yo))).mean(1),
                                (out*(t.sigmoid(z)-yo).square()).mean(1)]).cpu().numpy()
                draws[m]+=losses/15
                trace.append(dict(method=m,center=c,seed=s,max_gradient=err,nll_gap=abs(losses[0,0]-r.nll),
                                  nonpositive=float((slope[1:]<=0).double().mean())))
        print(c,flush=True)
    results=[]
    for m in models[1:]:
        for j,key in enumerate(['nll','brier']):
            z=draws['Risk'][j]-draws[m][j]
            results.append(dict(method='Risk',ref=m,metric=key,diff=z[0],**interval(z[1:])))
    adjust(pd.DataFrame(results)).to_csv(D/'calibration_refit.csv',index=False)
    pd.DataFrame(trace).to_csv(D/'refit_audit.csv',index=False)
if __name__=='__main__':run()
