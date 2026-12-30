"""Exploratory decomposition with common fields on both sides. No refitting."""
import numpy as np
import pandas as pd
from scipy.special import expit
from sklearn.metrics import roc_auc_score
from .audit import write
from .report import arrays,manifest,b,seeds,arms,sample,W


def run():
    result=[]
    audit=[]
    target=manifest()
    for kind,y,groups in [('common',b.y,b.groups),('external',np.array([int(v['y']) for v in target]),
                            np.array([v['center'] for v in target]))]:
        sums={}
        for index,c in enumerate(np.unique(groups)):
            take=groups==c
            a=y[take]
            w=sample(a,index) if kind=='external' else np.vstack([np.ones(len(a)),W[c]])
            means={m:[] for m in arms}
            covariances={m:[] for m in arms}
            for j,s in enumerate(seeds):
                prior=arrays(kind,'clinical')[j,take]
                loss0=np.logaddexp(0,(1-2*a)*prior)
                auc0=roc_auc_score(a,prior)
                for m in arms:
                    f=arrays(kind,m)[j,take]
                    z=f-prior
                    loss=np.logaddexp(0,(1-2*a)*f)
                    n,p=z[a==0].mean(),z[a==1].mean()
                    diff=loss-loss0
                    assert np.isclose(diff.mean(),diff[a==0].mean()*(1-a.mean())+diff[a==1].mean()*a.mean())
                    # Convexity: derivative of NLL(b+lambda*z) at zero, a direct check
                    # of whether adding the frozen visual evidence can help at any nonnegative scale.
                    slope=((expit(prior)-a)*z).mean()
                    residual=expit(prior)-a
                    means[m].append(residual*z)
                    covariances[m].append(residual.mean()*z.mean())
                    assert diff.mean()>=slope-1e-8
                    result.append(dict(protocol=kind,center=c,seed=s,method=m,auc=roc_auc_score(a,f),
                          auc_change=roc_auc_score(a,f)-auc0,nll=loss.mean(),nll_change=diff.mean(),
                          nll_change_neg=diff[a==0].mean(),nll_change_pos=diff[a==1].mean(),
                          oct_mid=(p+n)/2,oct_gap=p-n,initial_slope=slope))
            for m in arms:
                if m=='clinical':
                    continue
                z=w@np.mean(means[m],axis=0)/len(a)
                sums.setdefault(m,[]).append([z,np.mean(covariances[m])])
                u=np.mean(covariances[m])
                audit.append(dict(protocol=kind,method=m,center=c,slope=z[0],mean_term=u,
                                  covariance=z[0]-u,low=np.quantile(z[1:],.025),high=np.quantile(z[1:],.975)))
        for m,stats in sums.items():
            z=np.mean([q[0] for q in stats],axis=0)
            u=np.mean([q[1] for q in stats])
            audit.append(dict(protocol=kind,method=m,center='macro',slope=z[0],mean_term=u,
                              covariance=z[0]-u,low=np.quantile(z[1:],.025),high=np.quantile(z[1:],.975)))
    write(pd.DataFrame(audit),'slope_audit')
    df=pd.DataFrame(result)
    centers=df.groupby(['protocol','center','method']).mean().drop(columns='seed')
    summary=centers.groupby(['protocol','method']).mean()
    write(df,'increment_detail')
    write(centers.reset_index(),'increment_centers')
    write(summary.reset_index(),'increment')
    print(summary[['auc','nll','nll_change','oct_mid','oct_gap','initial_slope']].round(5))
    print(centers.loc[centers.index.get_level_values(2)=='Bound'].round(5).to_string())
    print(df.query("method=='Bound'").pivot(index=['protocol','center'],columns='seed',values='initial_slope').round(5))


if __name__=='__main__':
    run()
