"""Post-hoc replication over masks, no additional model fitting."""
from sampling_masks import *
from sampling_stats import W,interval,adjust,Y
def main():
 results={};rows=[]
 for m in ['fullvar','ABMIL','si_fullvar','kl_spatial','kl_spatial_si']:
  draws=[]
  for seed in [17,29,43]:
   data={k:t.empty((984,12,10) if k in ['a','v'] else (984,)) for k in ['a','v','off','z']}
   for c in b.centers:
    f,=Path('private/mil').rglob(f'projectedA_all_{c}_{seed}_{m}.npz')
    with np.load(f) as d:
     for k in data:data[k][d['ids']]=t.tensor(d[k]).float()
   a,v,off,z=data.values()
   rng=np.random.default_rng(8061)
   loss=lambda q:np.logaddexp(0,(1-2*Y)*q.numpy())
   samples=[]
   for _ in range(32):
    ix=t.tensor(np.sort(rng.random((984,12,10)).argsort(-1)[...,:5],axis=-1))
    pred=off+model(m,a,v,ix)
    samples.append([loss(pred)-loss(z),((pred>=0)!=(z>=0)).numpy()])
   draws.append(samples)
  mat=np.mean(draws,0)
  results[m]=mat[:,0].mean(0)
  macro=np.mean([mat[:,:,b.groups==c].mean(2) for c in W],0)
  d=results['fullvar']-results[m]
  boot=sum(w@d[b.groups==c]/w.shape[1] for c,w in W.items())/5
  row=dict(method=m,degradation=macro[:,0].mean(),mask_sd=macro[:,0].std(),flip=macro[:,1].mean(),improvement=rows[0]['degradation']-macro[:,0].mean() if rows else 0)
  if rows:row.update(interval(boot))
  rows.append(row)
 pd.concat([pd.DataFrame(rows[:1]),adjust(pd.DataFrame(rows[1:]))]).to_csv(out/'repeat_masks.csv',index=False)
if __name__=='__main__':main()
