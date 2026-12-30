"""Exploratory probability controls after observing Risk vs FullVar."""
from .select import np,pd,b,source,load,seeds,scalar,D
from .analyze import avg,loss,interval,adjust
from sklearn.linear_model import LogisticRegression
from scipy.special import expit
def run():
    rows=[]; pairs=[]; scores={}
    for m in ['R4','Weighted','Oblique','Prior','Shrink','Counter','Risk','Mix','Placebo']:
        for stage in ['original','platt']:
            z=np.empty((3,len(b.y)))
            for c in b.centers:
                for j,s in enumerate(seeds):
                    i,f,_,_=load(m,c,'outer',s)
                    slope=1.;offset=0.
                    if stage=='platt':
                        k,x,_=source(m,c,s)
                        lr=LogisticRegression(C=1,max_iter=2000).fit(x[:,None],b.y[k])
                        slope=lr.coef_[0,0];offset=lr.intercept_[0]
                        assert slope>0
                    z[j,i]=f*slope+offset
                    rows.append(dict(m=m,stage=stage,center=c,seed=s,slope=slope,offset=offset,
                                     **scalar(b.y[i],z[j,i])))
            scores[m,stage]=dict(nll=loss(z),brier=(expit(z)-b.y)**2)
    for stage in ['original','platt']:
        for ref in ['R4','Weighted','Oblique','Prior','Counter','Placebo']:
            for k in ['nll','brier']:
                p,d=avg(scores['Risk',stage][k]-scores[ref,'platt'][k])
                pairs.append(dict(method='Risk',stage=stage,ref=ref,metric=k,diff=p,**interval(d)))
    table=pd.DataFrame(rows)
    table.to_csv(D/'calibration_detail.csv',index=False)
    table.groupby(['m','stage'])[['auc','nll','brier','ece']].mean().to_csv(D/'calibration.csv')
    adjust(pd.DataFrame(pairs)).to_csv(D/'calibration_pairs.csv',index=False)
if __name__=='__main__':run()
