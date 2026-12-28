from .subspace import *
def check():
 df=pd.read_csv(D/'detail.csv')
 assert not df.duplicated(['m','tag','s','c']).any()
 assert not df[['auc','nll','H','within','between','stableFN']].isna().any().any()
 assert (df.groupby(['tag','m']).size()==15).all()
 assert np.abs(df.total-df.within-df.between).max()<1e-10
 rows=[]
 for c,s in itertools.product(b.centers,seeds):
  w,v,o=load('R4',s);idx=np.flatnonzero(b.groups==c)
  with np.load(P/f'fit_{c}_{s}_R4.npz') as d:
   z=d['z'];err=abs((o+(w*v).sum((1,2)))[idx]-z).max()
   net=b.Net(5120)
   net.load_state_dict(t.load(P/f'fit_{c}_{s}_R4.pt',map_location='cpu',weights_only=True))
   _,_,g=parts(t.tensor(d['w'],dtype=t.double).log(),t.tensor(d['v'],dtype=t.double))
   u,h=split(g)
   rows.append(dict(c=c,seed=s,max_logit_error=err,identity_error=float(((120*g).var(-1,unbiased=False).mean(1)-120*u.square().sum((1,2))).abs().max())))
   assert err<1e-4
  for m in one+two:
   with np.load(P/f'fit_{c}_{s}_{m}.npz') as d:
    np.testing.assert_array_equal(d['ids'],idx)
    np.testing.assert_allclose(d['o'],o[idx])
    assert np.isfinite(d['logs']).all()
 pd.DataFrame(rows).to_csv(D/'replay.csv',index=False)
 a=pd.read_csv(D/'gradient_log.csv')
 r=pd.read_csv(D/'initial.csv').groupby(['center','seed','m']).matched.mean().unstack()
 assert (r.max(1)-r.min(1)).max()<1e-5
 assert len(pd.read_csv(D/'probe.csv'))==270
 print('Verified',len(df),len(r),max(x['max_logit_error'] for x in rows))
if __name__=='__main__':check()
