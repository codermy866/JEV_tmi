"""Exploratory source-threshold resampling using identical patients for all methods."""
from .cross_stats import read,backbones,methods,seeds
from .statistics import W,y,np,pd,D,adjust,interval
def run():
    tests=[]
    df=pd.read_csv(D/'backbones.csv').set_index(['tag','method'])
    for tag in backbones:
        estimates={}
        for m in methods:
            results=[]
            for c,w in W.items():
                for s in seeds:
                    src=[];weights=[]
                    for h,ww in W.items():
                        if h==c:continue
                        idx,x,*_=read(tag,c,h,s,m)
                        p=y[idx]==1
                        src.append(x[p])
                        weights.append(ww[:,p])
                    xs=np.concatenate(src)
                    ix=np.argsort(xs)
                    k=len(xs)//10+1
                    count=np.column_stack(weights)[:,ix].cumsum(1)
                    cut=xs[ix[(count>=k).argmax(1)]]
                    idx,x,*_=read(tag,c,'outer',s,m)
                    pos=y[idx]==1
                    results.append(np.stack([(w[:,pos]*(x[pos]>=cut[:,None])).sum(1)/pos.sum(),
                                             (w[:,~pos]*(x[~pos]<cut[:,None])).sum(1)/(~pos).sum()]))
            estimates[m]=np.mean(results,axis=0)
        for m,r in [('R4','R0'),('Oblique','R4')]:
            for j,k in enumerate(['se','sp']):
                tests.append(dict(tag=tag,method=m,ref=r,metric=k,difference=df.loc[(tag,m),k]-df.loc[(tag,r),k],
                                  **interval(estimates[m][j]-estimates[r][j])))
    adjust(pd.DataFrame(tests)).to_csv(D/'cross_threshold_uncertainty.csv',index=False)
if __name__=='__main__':run()
