from .cross import methods,root,item,backbones,load
from .statistics import b,np,pd,D,seeds,avg,auc,midpoint,adjust,interval
from .eval import threshold,metrics,opp

def read(tag,c,h,s,m):
    with np.load(root/(item(tag,c,h,s,m)+'.npz')) as d:
        idx=d['ids']
        assert np.array_equal(idx,np.flatnonzero(b.groups==(h if h!='outer' else c)))
        assert np.isfinite(d['z']).all() and np.isfinite(d['grad'])
        return idx,d['z'],d['off'],float(d['seconds'])
def run():
    rows=[]; stats=[]; pairs=[]
    for tag in backbones:
        estimates={}
        for m in methods:
            f=np.full((3,984),np.nan)
            octscore=f.copy()
            binary=f.copy()
            elapsed=0.
            max_error=0.
            for c in b.centers:
                for j,s in enumerate(seeds):
                    ix,x,offset,dt=read(tag,c,'outer',s,m)
                    elapsed+=dt
                    src=[read(tag,c,h,s,m) for h in b.centers if h!=c]
                    elapsed+=sum(r[3] for r in src)
                    idx=np.concatenate([r[0] for r in src])
                    v=np.concatenate([r[1] for r in src])
                    assert np.array_equal(np.sort(idx),np.flatnonzero(b.groups!=c))
                    cut=threshold(v,b.y[idx],.9)
                    f[j,ix]=x
                    octscore[j,ix]=x-offset
                    binary[j,ix]=x>=cut
                    if m!='Oblique':
                        w,a,o=load(m,s,tag)
                        max_error=max(max_error,abs(x-(o+(w*a).sum((1,2)))[ix]).max())
                    rows.append(dict(tag=tag,method=m,center=c,seed=s,cut=cut,**metrics(x,offset,b.y[ix]),
                                     **opp(b.y[ix],x,cut)))
            assert np.isfinite(f).all() and max_error<1e-4
            a={'auc':auc(f),'mid_sd':midpoint(octscore),'se':avg(binary,1),'sp':avg(1-binary,0)}
            estimates[m]=a
            stats.append(dict(tag=tag,method=m,seconds=elapsed,replay=max_error if m!='Oblique' else None,
                              **{k:r[0] for k,r in a.items()}))
        for m,r in [('R4','R0'),('Oblique','R4')]:
            for k in estimates[m]:
                p,w=estimates[m][k]
                q,u=estimates[r][k]
                pairs.append(dict(tag=tag,method=m,ref=r,metric=k,difference=p-q,**interval(w-u)))
    assert len(rows)==135 and len(list(root.glob('*.npz')))==675
    pd.DataFrame(rows).to_csv(D/'backbone_detail.csv',index=False)
    pd.DataFrame(stats).to_csv(D/'backbones.csv',index=False)
    adjust(pd.DataFrame(pairs)).to_csv(D/'backbone_paired.csv',index=False)
    print(pd.DataFrame(stats).round(5))
if __name__=='__main__':run()
