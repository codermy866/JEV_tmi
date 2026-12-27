from .conditional_eval import *
from .stats import avg,fitcal
from scipy.stats import beta
def analyze(ms,pre=False,tag='projectedA',mode='all'):
 tables=[[] for _ in range(7)]
 cond,cls,risks,direction,geo,cert,detail=tables
 ref=get(5,tag,mode)
 for m in ms:
  d=get(m,tag,mode)
  if mode=='all' and m!=1:np.testing.assert_allclose(d['off'],ref['off'],atol=1e-5)
  for j,s in enumerate(seeds):
   a={k:v[j] for k,v in d.items()}
   z=a['z'];o=a['off'];ok=(z>=0)==Y;initial=(ref['off'][j]>=0)==Y
   cat=np.select([ok&initial,ok&~initial,~ok&initial],['A','B','C'],'D')
   sign=a['direction'];a['agree']=(sign==d['direction'][j-1]).mean((1,2))
   for c in b.centers:
    i=b.groups==c;key=dict(tag=tag,mode=mode,m=m,center=c,seed=s)
    A,B,C,D=[int(sum(i&(cat==k))) for k in 'ABCD']
    sl,it=fitcal(Y[i],z[i])
    detail.append(dict(**key,**scalar(Y[i],z[i]),n=i.sum(),A=A,B=B,C=C,D=D,correction=B/(B+D),damage=C/(A+C),net_correction=(B-C)/i.sum(),stable=(~ok[i]&a['co'][i,4]).mean(),stableFN=(~ok[i&(Y==1)]&a['co'][i&(Y==1),4]).mean(),slope=sl,intercept=it,oct_sd=a['oct'][i].std(),inc=a['D'][i].mean(),ca3=a['ca'][i,2].mean(),ca5=a['ca'][i,4].mean(),ca8=a['ca'][i,7].mean(),K=a['K'][i].mean(),**{k:a[k][i,4].mean() for k in ['rho','harm','benefit','net','flip','coc','coc01']},window=a['window'][i].mean(),gap=a['gap'][i].mean()))
    if mode!='all' or tag!='projectedA':continue
    for name,q in [('all',i),('positive',Y==1),('negative',Y==0),('low',ref['off'][j]<-1),('high',ref['off'][j]>1),('mid',abs(ref['off'][j])<=1)]+[(k,cat==k) for k in 'ABCD']:
     ix=i&q
     if not ix.any():continue
     r=dict(**key,group=name,n=ix.sum());delta=a['D'][ix]
     cond.append(dict(**r,mean=delta.mean(),improve=(delta<0).mean(),worsen=(delta>0).mean(),gain=np.maximum(-delta,0).mean(),loss=np.maximum(delta,0).mean(),margin=a['margin'][ix].mean(),sd=a['oct'][ix].std()))
     direction.append(dict(**r,**{k:a[k][ix].mean() for k in ['positive','negative','posmass','negmass','siteagree','agree']}))
     if name in 'ABCD' or name=='all':
      cls.append(dict(**r,**{k:a[k][ix].mean() for k in ['oct','entropy','neff','peak','top','within','between','K','posmass','negmass']},flip=a['flip'][ix,4].mean(),rho=a['rho'][ix,4].mean()))
     if name in ['low','high','mid']:continue
     vec={k:a[k][ix].mean(0) for k in ['harm','benefit','net','flip','cancel','coc','coc01','dmax']}
     for k in range(10):
      risks.append(dict(**r,k=k+1,**{t:vec[t][k] for t in ['harm','benefit','net','flip','cancel']}))
      if name=='all':cert.append(dict(**r,k=k+1,**{t:vec[t][k] for t in ['coc','coc01','dmax']}))
    n=(~a['co'][i,4]).sum();draw=512 if m in [5,6,7,9,50,51] else 128
    geo.append(dict(**key,**{k:a[k][i].mean() for k in ['window','gap','site','even','randomgroup','windowrho','gaprho']},random=a['flip'][i,4].mean(),anyflip=n/i.sum(),miss=a['miss'][i,4].sum(),at_risk=n,draws=draw,zero_upper=beta.ppf(.975,1,draw)))
 rows=pd.DataFrame(detail)
 if mode=='all' and tag=='projectedA':
  for j,(a,name) in enumerate(zip(tables,['conditional_value','group_profile','harm_benefit','directional_influence','sampling_geometry','conditional_certification','detail'])):
   if j==6 and not pre:continue
   p=pd.DataFrame(a)
   if j==6:name='correction_damage'
   p.to_csv(dest/(name+'.csv'),index=False)
   if j<5:p.to_csv(dest/(f'0{j+3}_'+('correction_damage' if j==1 else name)+'.csv'),index=False)
 return rows
if __name__=='__main__':
 a=analyze(list(hist),True)
 h=a.groupby('m').mean(numeric_only=True)
 h.to_csv(dest/'historical.csv')
 print(h.loc[[0,5,6,9],['auc','nll','correction','damage','harm','benefit','stableFN']])
