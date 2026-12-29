"""Exploratory follow-up after observing the NLL change. No model fitting."""
from .statistics import D,np,avg,pd,P,y,interval,adjust,loss
from scipy.special import expit
def run():
    cases=[('R4','f'),('R4','Platt'),('Weighted','Platt'),('Orthogonal','f'),('Frame','f'),
           ('Unbalanced','f'),('Random','f'),('Permuted','f'),('Oblique','Platt')]
    rows=[]
    def risk(f,k):
        return loss(f) if k=='nll' else (expit(f)-y)**2
    a=np.load(P/'stats_Oblique.npz')['f']
    for m,mode in cases:
        z=np.load(P/f'stats_{m}.npz')[mode]
        for k in ['nll','brier']:
            delta=risk(a,k)-risk(z,k)
            point,draw=avg(delta)
            rows.append(dict(method='Oblique',reference=m,scoring=mode,metric=k,difference=point,**interval(draw)))
    adjust(pd.DataFrame(rows)).to_csv(D/'exploratory_probability.csv',index=False)
if __name__=='__main__':run()
