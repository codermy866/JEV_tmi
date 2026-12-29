"""Fixed-model paired bootstrap, one resampling weight per patient across arms and seeds."""
from .eval import b,np,pd,base,arms,P,D,seeds
from sampling_stats import W,boot,interval,adjust
import json
y=b.y.astype(int)
def avg(z,label=None):
    point=[]; draws=[]
    for c,w in W.items():
        ix=b.groups==c
        k=np.ones(ix.sum(),bool) if label is None else y[ix]==label
        a=z[:,ix][:,k].mean(0)
        point.append(a.mean())
        draws.append(w[:,k]@a/len(a))
    return np.mean(point),np.mean(draws,axis=0)
def midpoint(z):
    loc=[]; draws=[]
    for c,w in W.items():
        ix=b.groups==c
        p=y[ix]==1
        a=z[:,ix]
        loc.append(.5*(a[:,p].mean(1)+a[:,~p].mean(1)))
        draws.append(.5*((w[:,p]@a[:,p].T)/p.sum()+(w[:,~p]@a[:,~p].T)/(~p).sum()))
    return np.std(loc,axis=0).mean(),np.std(draws,axis=0).mean(1)
def auc(z):
    from sklearn.metrics import roc_auc_score
    return np.mean([roc_auc_score(y[b.groups==c],a[b.groups==c]) for c in b.centers for a in z]),boot(z)
def loss(z):
    return np.logaddexp(0,(1-2*y)*z)
def run():
    samples={}; ci=[]; rows=[]
    for m in base+arms:
        d=dict(np.load(P/f'stats_{m}.npz'))
        a={'auc':auc(d['f']),'nll':avg(loss(d['f'])),'mid_sd':midpoint(d['oct']),
           'se':avg(d['S90_positive'],1),'sp':avg(1-d['S90_positive'],0),
           'stableFN':avg(d['S90_stable'],1),'zero_se':avg(d['zero_positive'],1),
           'zero_sp':avg(1-d['zero_positive'],0),'zero_FN':avg(d['zero_stable'],1),
           'H':avg(d['H']),'flip':avg(d['flip'])}
        for rule in ('Platt','Split','Clinical'):
            a[rule+'_nll']=avg(loss(d[rule]))
            a[rule+'_auc']=auc(d[rule])
        samples[m]=a
        for k,(pt,w) in a.items():
            ci.append(dict(method=m,metric=k,estimate=pt,lo=np.quantile(w,.025),hi=np.quantile(w,.975)))
    def contrast(a,r,k,family,rk=None):
        rk=rk or k
        p,d=samples[a][k]
        q,e=samples[r][rk]
        rows.append(dict(family=family,method=a,reference=r,metric=k,ref_metric=rk,
                         difference=p-q,**interval(d-e)))
    for r in ['R0','Weighted','R3m']:
        for k in ['auc','se','sp','stableFN']:contrast('R4',r,k,'baseline')
    for k in ['mid_sd','auc','se','sp','stableFN']:contrast('Oblique','R4',k,'projection')
    for r in arms[1:]+['R0','Weighted','R3m','R10','Half']:
        for k in ['mid_sd','auc']:contrast('Oblique',r,k,'ablation')
    for a,r in [('R4','R0'),('R4','R3m'),('R4','Weighted'),('Oblique','R4')]:
        for k in ['zero_se','zero_sp','zero_FN','nll','H','flip']:
            contrast(a,r,k,'secondary')
    for a in ['R4','R0','Weighted','R3m','Oblique']:
        for k,rk in [('Platt_nll','nll'),('Split_nll','Platt_nll'),('Split_auc','auc'),
                     ('Split_auc','Clinical_auc'),('Split_nll','Clinical_nll')]:
            contrast(a,a,k,'calibration',rk)
    pd.DataFrame(ci).to_csv(D/'ci.csv',index=False)
    paired=pd.concat([adjust(g) for _,g in pd.DataFrame(rows).groupby('family')])
    paired.to_csv(D/'paired.csv',index=False)
    details=pd.read_csv(D/'detail.csv')
    df=pd.read_csv(D/'manifest.csv')
    assert len(df)==975 and not df.duplicated(['method','center','held','seed']).any()
    assert len(details)==195 and not details.duplicated(['method','center','seed']).any()
    assert df.max_replay_error.max()<1e-4
    assert df.groupby(['method','held']).size().isin([12,15]).all()
    pol=pd.read_csv(D/'thresholds.csv')
    center=details.merge(pol[pol.policy=='S90'],on=['method','center','seed'],validate='1:1')
    center.groupby(['method','center']).mean(numeric_only=True).drop(columns='seed').to_csv(D/'centers.csv')
    summary=center.groupby(['method']).mean(numeric_only=True).drop(columns='seed')
    summary['mid_sd']=[samples[m]['mid_sd'][0] for m in summary.index]
    summary['worst_auc']=center.groupby(['method','center']).auc.mean().groupby(level=0).min()
    summary['worst_se90']=center.groupby(['method','center']).se.mean().groupby(level=0).min()
    summary.to_csv(D/'summary.csv')
    df.groupby('method').agg(fits=('seed','size'),gpu_seconds=('seconds','sum'),peakMB=('peakMB','max'),
                             max_replay=('max_replay_error','max')).to_csv(D/'compute.csv')
    print(summary[['auc','ap','nll','se','sp','stableFN','mid_sd']].round(5))
if __name__=='__main__':run()
