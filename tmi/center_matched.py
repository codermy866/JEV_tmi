from center_eval import *
def run():
 h=pd.read_csv('results/decision_sensitivity/training_manifest.csv')
 ver=h[h.tag=='projectedA'].set_index(['mode','outer','seed','method']).version
 rows=[];tests=[]
 for mode in ['all','oct']:
  for fam,pair in [('V',['B06','B05']),('A',['B11','B10'])]:
   data=[]
   for method in pair:
    a,v=np.empty((2,3,984,12,10));o,z=np.empty((2,3,984))
    for j,s in enumerate(seeds):
     for c in b.centers:
      with np.load(f'private/previous/projectedA_{mode}_{c}_{s}_{method}.npz') as f:
       assert ver[mode,c,s,method]==str(f['version'])
       i=f['ids'];assert np.array_equal(i,np.flatnonzero(b.groups==c))
       for x,key in zip([a,v,z,o],['a','v','z','off']):x[j,i]=f[key]
    w=softmax(a.reshape(3,984,120),axis=2).reshape(a.shape)
    np.testing.assert_allclose(o+(w*v).sum((2,3)),z,atol=3e-5,rtol=1e-5)
    item={'nll':loss(z)}
    for kind,k in [('random',5),('window',5),('shift',3),('random',8),('random',2)]:
     sub=np.stack([sample(w[j],v[j],k,kind)[0] for j in range(3)])+o[:,None]
     mse=((sub-z[:,None])**2).mean(1)
     extra=loss(sub).mean(1)-loss(z)
     item[kind+str(k)+'_mse']=mse;item[kind+str(k)+'_extra']=extra
     rows.append(dict(mode=mode,family=fam,method=method,design=kind,k=k,mse=macro(mse),extra_nll=macro(extra),flip=macro((sub>=0)!=(z[:,None]>=0))))
    data.append(item)
   for key in item:
    diff=data[0][key]-data[1][key]
    tests.append(dict(mode=mode,family=fam,metric=key,delta=macro(diff),**interval(draw(diff))))
 pd.DataFrame(rows).to_csv(out/'matched_budget.csv',index=False)
 adjust(pd.DataFrame(tests)).to_csv(out/'matched_tests.csv',index=False)
if __name__=='__main__':run()
