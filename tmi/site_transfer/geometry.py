"""Exploratory, label-independent finite-population distances, never used to tune a method."""
from .train import b,np,D,Path
from sampling_stats import W,interval,adjust
import pandas as pd
def run():
    rows=[]; tests=[]
    for tag in ['projectedA','dinov2B','visionfmB','jev']:
        f=b.BASE/'frame_hidden.npy' if tag=='jev' else Path('private')/(tag+'.npy')
        x=np.load(f,mmap_mode='r')
        assert x.shape[:3]==(984,12,10)
        values=[]
        for i in range(0,len(x),16):
            a=np.asarray(x[i:i+16],dtype=np.float64)
            a=a/np.maximum(np.linalg.norm(a,axis=3,keepdims=True),1e-12)
            y=a.reshape(len(a),120,-1)
            # Identity for mean squared distance of all pairs without replacement.
            pop=2*120/119*y.var(1).sum(1)
            site=2*10/9*a.var(2).sum(-1).mean(1)
            adj=np.square(np.diff(a,axis=2)).sum(3).mean((1,2))
            assert (site>0).all() and (pop>0).all()
            values.append(np.c_[pop,site,adj,1-site/pop,1-adj/site])
        df=pd.DataFrame(np.concatenate(values),columns=['all_pairs','site_pairs','adjacent','site_reduction','adjacent_reduction'])
        assert np.isfinite(df).all().all()
        for c in b.centers:rows.append(dict(tag=tag,center=c,**df[b.groups==c].mean().to_dict()))
        for k in ['site_reduction','adjacent_reduction']:
            draws=[]
            for c,w in W.items():
                v=df.loc[b.groups==c,k].to_numpy()
                draws.append(np.r_[v.mean(),w@v/len(v)])
            z=np.mean(draws,0)
            tests.append(dict(tag=tag,quantity=k,mean=z[0],**interval(z[1:])))
        print(tag,tests[-2]['mean'],tests[-1]['mean'],flush=True)
    pd.DataFrame(rows).to_csv(D/'feature_geometry.csv',index=False)
    adjust(pd.DataFrame(tests)).to_csv(D/'feature_geometry_ci.csv',index=False)
if __name__=='__main__':run()
