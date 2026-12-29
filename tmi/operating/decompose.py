"""Descriptive score-shift attribution and threshold-free high-sensitivity ROC area."""
from .statistics import b,W,y,np,pd,D,P,base,arms,seeds,adjust,interval

def split(a,z,p):
    d=z-a
    shift=(d[p].mean()+d[~p].mean())/2
    def val(x,k):
        return (x[p]>=0).mean() if k=='se' else (x[~p]<0).mean()
    out=dict(shift=shift,shift_pos=d[p].mean(),shift_neg=d[~p].mean())
    for k in ['se','sp']:
        total=val(z,k)-val(a,k)
        location=.5*((val(a+shift,k)-val(a,k))+(val(z,k)-val(z-shift,k)))
        out.update({k+'_total':total,k+'_location':location,k+'_residual':total-location})
    return out

def lower(z,p,w,fraction):
    # Integral of specificity for sensitivities 1-fraction to 1. Randomize boundaries.
    pos=np.sort(z[p])
    neg=np.sort(z[~p])
    assert len(np.unique(z))==len(z)
    wp=w[:,np.flatnonzero(p)[np.argsort(z[p])]]
    wn=w[:,np.flatnonzero(~p)[np.argsort(z[~p])]]
    tot=len(pos)*fraction
    cap=np.minimum(np.cumsum(wp,1),tot)
    weights=np.diff(cap,axis=1,prepend=0)
    cdf=np.cumsum(wn,axis=1)/len(neg)
    frac=np.column_stack((np.zeros(len(w)),cdf))[:,np.searchsorted(neg,pos)]
    return (weights*frac).sum(1)/tot

def run():
    data={m:np.load(P/f'stats_{m}.npz')['f'] for m in base+arms}
    changes=[]; roc=[]; diff=[]; sample={}
    for c,w in W.items():
        i=b.groups==c
        p=y[i]==1
        for j,s in enumerate(seeds):
            for a,r in [('R4','R0'),('R4','Weighted'),('Oblique','R4')]:
                changes.append(dict(center=c,seed=s,method=a,ref=r,**split(data[r][j,i],data[a][j,i],p)))
    for m in ['R0','R4','R3m','Weighted','Oblique','R10']:
        for fraction in [.1,.2]:
            vals=[]
            for c,w in W.items():
                i=b.groups==c
                p=y[i]==1
                weights=np.vstack((np.ones(w.shape[1]),w))
                for j,s in enumerate(seeds):
                    vals.append(lower(data[m][j,i],p,weights,fraction))
            v=np.mean(vals,axis=0)
            sample[m,fraction]=v
            roc.append(dict(method=m,lower_sensitivity=1-fraction,mean_sp=v[0],
                            low=np.quantile(v[1:],.025),high=np.quantile(v[1:],.975)))
    for m,r in [('R4','R0'),('R4','Weighted'),('R4','R3m'),('R4','R10'),('Oblique','R4')]:
        for fraction in [.1,.2]:
            x=sample[m,fraction]-sample[r,fraction]
            diff.append(dict(method=m,ref=r,lower_sensitivity=1-fraction,difference=x[0],**interval(x[1:])))
    pd.DataFrame(changes).to_csv(D/'attribution.csv',index=False)
    pd.DataFrame(roc).to_csv(D/'high_sensitivity.csv',index=False)
    adjust(pd.DataFrame(diff)).to_csv(D/'high_sensitivity_paired.csv',index=False)
if __name__=='__main__':run()
