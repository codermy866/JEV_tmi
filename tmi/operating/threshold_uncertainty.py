"""Sensitivity analysis. Resample source patients when estimating each threshold."""
from .statistics import b,W,y,np,pd,D,P,base,arms,seeds,adjust,interval
from .eval import read,threshold,maxima
def run():
    rows=[]; samples={}; tests=[]
    for m in ('R4','R0','R3m','Weighted','Oblique'):
        results=[]
        for c,w in W.items():
            blocks=[]
            for h,w0 in W.items():
                if h==c:continue
                p=y[b.groups==h]==1
                blocks.append(w0[:,p])
            weights=np.column_stack(blocks)
            for s in seeds:
                src=[]
                for h in W:
                    if h==c:continue
                    ids,_,_,_,f,_=read(c,h,s,m)
                    src.append(f[y[ids]==1])
                pos=np.concatenate(src)
                order=np.argsort(pos)
                k=int(len(pos)*.1)+1
                idx=np.argmax(np.cumsum(weights[:,order],axis=1)>=k,axis=1)
                cuts=pos[order[idx]]
                ids,att,v,o,f,_=read(c,'outer',s,m)
                a=y[ids]==1
                smax=np.empty(len(ids))
                # Max score for arbitrary k=5, computed by a monotone sign test.
                lo=o+v.min((1,2))
                hi=o+v.max((1,2))
                for _ in range(50):
                    middle=(lo+hi)/2
                    more=maxima(att*(v+(o-middle)[:,None,None]))['random']>=0
                    lo,hi=np.where(more,middle,lo),np.where(more,hi,middle)
                smax=np.maximum(f,(lo+hi)*.5)
                def freq(cond,mask):
                    return (w[:,mask]*cond[:,mask]).sum(1)/mask.sum()
                vals=np.stack([freq(f>=cuts[:,None],a),freq(f<cuts[:,None],~a),freq(smax<cuts[:,None],a)])
                results.append(vals)
                rows.append(dict(method=m,center=c,seed=s,cut=pos[order[k-1]],cut_low=np.quantile(cuts,.025),
                                 cut_high=np.quantile(cuts,.975),sd=cuts.std()))
        samples[m]=np.mean(results,axis=0)
    ref=pd.read_csv(D/'summary.csv').set_index('method')
    for a,r in [('R4','R0'),('R4','R3m'),('R4','Weighted'),('Oblique','R4')]:
        for j,k in enumerate(['se','sp','stableFN']):
            tests.append(dict(method=a,ref=r,metric=k,difference=ref.loc[a,k]-ref.loc[r,k],
                              **interval(samples[a][j]-samples[r][j])))
    pd.DataFrame(rows).to_csv(D/'threshold_ci.csv',index=False)
    adjust(pd.DataFrame(tests)).to_csv(D/'threshold_uncertainty.csv',index=False)
if __name__=='__main__':run()
