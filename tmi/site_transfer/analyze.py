"""Paired resampling across folds. Conditioning on the trained networks and source selection."""
from collections import defaultdict
import hashlib
from .select import methods,load,source,scalar,b,np,pd,seeds,D,P
from .policy import calculate
from .residual import extra
import time
from pathlib import Path
from operating.statistics import auc,midpoint,avg,loss
from sampling_stats import W,interval,adjust
from scipy.special import expit

def evaluate(m,choice,detail,opers,thresholds,perf):
    # Evaluate the sorted empirical CDF using the same weights as the source threshold draws.
    data=defaultdict(list)
    z=np.full((3,len(b.y)),np.nan)
    octlog=z.copy()
    for c,w in W.items():
        arm=choice[c] if m in ['Locked','RiskLocked'] else m
        site=defaultdict(list)
        for j,s in enumerate(seeds):
            i,f,o,record=load(arm,c,'outer',s)
            assert np.isnan(z[j,i]).all()
            z[j,i]=f
            octlog[j,i]=f-o
            y=b.y[i].astype(int)
            pos=y==1
            detail.append(dict(method=m,center=c,seed=s,**scalar(y,f),
                               mid=((f-o)[pos].mean()+(f-o)[~pos].mean())/2,
                               gap=(f-o)[pos].mean()-(f-o)[~pos].mean()))
            cuts,rho=calculate(arm,c,s,m in ['R4','Locked','Weighted'])
            src,sv,_=source(arm,c,s)
            groups=b.groups[src]
            label=b.y[src]
            weights=np.vstack((np.ones(len(i)),w)).astype('int16')
            for name,th in cuts.items():
                se=(weights[:,pos]*(f[pos]>=th[:,None])).sum(1)/pos.sum()
                sp=(weights[:,~pos]*(f[~pos]<th[:,None])).sum(1)/(~pos).sum()
                src_se=[];src_sp=[]
                for h in np.unique(groups):
                    src_se.append(np.mean(sv[(groups==h)&(label==1)]>=th[0]))
                    src_sp.append(np.mean(sv[(groups==h)&(label==0)]<th[0]))
                thresholds.append(dict(method=m,outer=c,seed=s,policy=name,cut=th[0],
                                       low=np.quantile(th[1:],.025),high=np.quantile(th[1:],.975),
                                       budget_rho=rho if name=='Budget' else -1,
                                       source_se=np.mean(src_se),source_sp=np.mean(src_sp),worst_source_se=min(src_se),
                                       se=se[0],sp=sp[0]))
                site[name].append(np.stack([se,sp]))
        for name,values in site.items():data[name].append(np.mean(values,axis=0))
    assert np.isfinite(z).all()
    np.savez(P/f'outer_{m}.npz',z=z,oct=octlog)
    draws={}
    for name,vals in data.items():
        a=np.stack(vals)
        se,sp=a.mean(0)
        m0=dict(se=se,sp=sp,min_se=a[:,0].min(0),min_sp=a[:,1].min(0),
                se_shortfall=np.maximum(.90-a[:,0],0).mean(0))
        opers.append(dict(method=m,policy=name,**{k:q[0] for k,q in m0.items()}))
        for k,q in m0.items():draws[name+'_'+k]=(q[0],q[1:])
    draws.update(dict(auc=auc(z),nll=avg(loss(z)),mid_sd=midpoint(octlog),
                     brier=avg((expit(z)-b.y)**2)))
    perf[m]=draws
    print(m,'complete',flush=True)

def run():
    assert hashlib.sha256((D/'locked.csv').read_bytes()).hexdigest()==(P/'lock_digest').read_text()
    choice=pd.read_csv(D/'locked.csv').set_index('outer').choice.to_dict()
    while not all(Path('private/logs/st_outer_risk_'+str(w)+'.ok').exists() for w in [0,1]):time.sleep(6)
    risk_choice=pd.read_csv(D/'risk_locked.csv').set_index('outer').choice.to_dict()
    methods.extend(extra)
    detail=[];opers=[];thresholds=[];perf={};manifest=[]
    for m in methods+['Locked','RiskLocked']:
        evaluate(m,risk_choice if m=='RiskLocked' else choice,detail,opers,thresholds,perf)
        if m not in ['Locked','RiskLocked']:
            for c in b.centers:
                for h in [*b.centers,'outer']:
                    if h==c:continue
                    for s in seeds:manifest.append(load(m,c,h,s)[3])
    d=pd.DataFrame(detail)
    o=pd.DataFrame(opers)
    t=pd.DataFrame(thresholds)
    log=pd.DataFrame(manifest)
    assert len(log[log.origin=='new'])==1125 and len(log)==1575
    assert not log.duplicated(['method','outer','held','seed']).any()
    assert not t.duplicated(['method','outer','seed','policy']).any()
    for name,g in [('detail',d),('policies',o),('thresholds',t),('training',log)]:
        g.to_csv(D/f'{name}.csv',index=False)
    rows=[];ci=[]
    def pair(family,m,r,k,ref_key=None):
        ref_key=ref_key or k
        p,u=perf[m][k]
        q,v=perf[r][ref_key]
        rows.append(dict(family=family,method=m,ref=r,metric=k,ref_metric=ref_key,diff=p-q,**interval(u-v)))
    for m,r in [('Site','Fake'),('Site','Patient'),('Site','R4'),('Path','Scramble'),('Path','R4')]:
        pair('topology',m,r,'auc')
    for m in ['Prior','Shrink','Counter','Locked']:
        for r in ['R4','Oblique']:
            for k in ['auc','nll','mid_sd']:pair('transfer',m,r,k)
    for r in ['R4','Weighted']:
        for k in ['se','sp','min_se']:pair('operating','Locked',r,'Pool_'+k)
    for m in ['Locked','R4','Weighted']:
        for mode in ['Equal','Worst','HalfRisk','Budget']:
            for k in ['se','sp','min_se']:
                pair('operating' if mode in ['Equal','Worst'] else 'additional',m,m,mode+'_'+k,'Pool_'+k)
    for m,r in [('Risk','R4'),('Risk','Placebo'),('Risk','Prior'),('RiskLocked','R4'),('RiskLocked','Locked')]:
        for k in ['auc','nll','mid_sd','Pool_se','Pool_sp']:pair('residual',m,r,k)
    for m in ['R4','Locked']:
        for k in ['auc','nll']:pair('qg',m,'QG',k)
    for m in methods+['Locked','RiskLocked']:
        for k,(p,x) in perf[m].items():
            ci.append(dict(method=m,metric=k,estimate=p,low=np.quantile(x,.025),high=np.quantile(x,.975)))
        if m!='R4':
            for k in ['auc','nll','mid_sd','Pool_min_se','Pool_sp','Pool_se']:
                if not any(r['method']==m and r['ref']=='R4' and r['metric']==k for r in rows):
                    pair('descriptive',m,'R4',k)
    pd.DataFrame(ci).to_csv(D/'ci.csv',index=False)
    paired=pd.concat([adjust(g) for _,g in pd.DataFrame(rows).groupby('family')])
    paired.to_csv(D/'paired.csv',index=False)
    c=d.merge(t[t.policy=='Pool'].rename(columns={'outer':'center'})[['method','seed','center','se','sp']],
              on=['method','seed','center'],validate='1:1')
    centers=c.drop(columns='seed').groupby(['method','center']).mean()
    centers.to_csv(D/'centers.csv')
    summary=centers.groupby('method').mean()
    summary['mid_sd']=[perf[m]['mid_sd'][0] for m in summary.index]
    for key in ['se','sp','auc']:summary['worst_'+key]=centers[key].groupby('method').min()
    summary.to_csv(D/'summary.csv')
    print(summary[['auc','nll','mid_sd','se','sp','worst_se']].round(5))
if __name__=='__main__':run()
