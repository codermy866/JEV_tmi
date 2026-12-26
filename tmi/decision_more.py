from decision_stats import *
def run():
 global boot
 raw=boot;memo={}
 def cached(x):
  if id(x) not in memo:memo[id(x)]=raw(x)
  return memo[id(x)]
 boot=cached
 tests=[]
 for m in ['D03','D04','D05','D06','D08','D09','D10']:
  z=pred(m)
  for r in ['M06','D08','D04']:
   if r==m:continue
   f=pred(r)
   for metric in ['auc','nll','brier']:
    if metric=='auc':
     def score(a):return np.mean([scalar(Y[b.groups==c],v[b.groups==c])['auc'] for c in b.centers for v in a])
     delta=score(z)-score(f);d=boot(z)-boot(f)
    else:
     loss=lambda a:np.logaddexp(0,(1-2*Y)*a) if metric=='nll' else (expit(a)-Y)**2
     diff=(loss(z)-loss(f)).mean(0)
     delta=np.mean([diff[b.groups==c].mean() for c in W]);d=sum(w@diff[b.groups==c]/w.shape[1] for c,w in W.items())/5
    tests.append(dict(method=m,ref=r,metric=metric,delta=delta,**interval(d)))
 adjust(pd.DataFrame(tests)).to_csv(out/'spatial_exploratory.csv',index=False)
 table=pd.read_csv(out/'backbone_comparison.csv')
 rows=[]
 for mode in ['oct','all']:
  sub=table[table['mode']==mode].pivot(index='tag',columns='method',values='auc')
  base=boot(pred('M11',mode))-boot(pred('M07',mode))
  vals=sub.X11-sub.X07
  for tag in sub.index:
   d=base if tag=='projectedA' else boot(pred('X11',mode,tag))-boot(pred('X07',mode,tag))
   rows.append(dict(mode=mode,tag=tag,delta=vals[tag],**interval(d),interaction=vals[tag]-vals.projectedA,interaction_low=np.quantile(d-base,.025),interaction_high=np.quantile(d-base,.975)))
 adjust(pd.DataFrame(rows)).to_csv(out/'backbone_interaction.csv',index=False)
if __name__=='__main__':run()
