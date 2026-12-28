from .subspace import *
from observation_sufficiency.evaluate import corr
from scipy.optimize import linear_sum_assignment
from sklearn.preprocessing import StandardScaler
from scipy.spatial.distance import cdist
def run():
 rows=[];paired=[];match=[]
 for m in ['R0','R4','R3m','R5m','R6m','R7m','R8m','R9m','Entropy','Smooth','b25','b50']:
  a=dict(np.load(P/f'stats_projectedA_{m}.npz'));ref=dict(np.load(P/'stats_projectedA_R4.npz'))
  for j,s in enumerate(seeds):
   w,v,o=load(m,s);z=a['z'][j];g=w*(v-z[:,None,None]);d=abs(g)/(1-w)
   for c in b.centers:
    i=b.groups==c
    rows.append(dict(m=m,s=s,c=c,weight=corr(w[i],d[i]).mean(),gradient=corr(abs(g[i]),d[i]).mean()))
    def features(x):return np.column_stack([abs(x[k][j,i]) for k in ['margin','z','o']])
    if m!='R4':
     x=features(ref);y=features(a);sd=StandardScaler().fit(np.vstack([x,y]))
     distance=cdist(sd.transform(x),sd.transform(y))
     r,l=linear_sum_assignment(distance)
     mask=distance[r,l]<.5
     if mask.sum()>=10:
      r,l=r[mask],l[mask]
      paired.append(dict(m=m,s=s,c=c,n=len(r),distance=distance[r,l].mean(),**{k:ref[k][j,i][r].mean()-a[k][j,i][l].mean() for k in ['between','within','eta','H','delta']}))
    if m=='R4':
     ix=np.flatnonzero(i&a['base_error'][j])
     pos=ix[a['ok'][j,ix]];neg=ix[~a['ok'][j,ix]]
     if min(len(pos),len(neg))>=2:
      x=features(a);ix0=np.flatnonzero(i);x=StandardScaler().fit_transform(x)
      dist=cdist(x[np.searchsorted(ix0,pos)],x[np.searchsorted(ix0,neg)])
      r,l=linear_sum_assignment(dist)
      match.append(dict(s=s,c=c,n=len(r),distance=dist[r,l].mean(),**{k:a[k][j,pos[r]].mean()-a[k][j,neg[l]].mean() for k in ['between','within','eta','H']}))
 pd.DataFrame(rows).groupby('m').mean(numeric_only=True).drop(columns='s').to_csv(D/'influence.csv')
 pd.DataFrame(paired).to_csv(D/'margin_match.csv',index=False)
 pd.DataFrame(match).groupby('c').mean(numeric_only=True).drop(columns='s').to_csv(D/'correction_match.csv')
if __name__=='__main__':run()
