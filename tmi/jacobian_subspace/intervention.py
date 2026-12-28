from .subspace import *
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score
def perturb(w,v,o,g):
 B=basis().numpy();flat=g.reshape(len(g),-1)
 rand=np.random.default_rng(735).normal(size=flat.shape)
 rand-=rand.mean(1,keepdims=True)
 u,h=split(t.from_numpy(g))
 dirs={'within':u.numpy(),'between':h.numpy(),'random':rand.reshape(g.shape),'rank108':(flat-(flat@B)@B.T).reshape(g.shape)}
 f=o+(w*v).sum((1,2));res={}
 for name,x in dirs.items():
  norm=np.linalg.norm(x.reshape(len(g),-1),axis=1)
  unit=x/np.maximum(norm,1e-25)[:,None,None]
  for r in [.01,.1,1.]:
   dw=w*np.exp(unit*r);z=o+(dw*v).sum((1,2))/dw.sum((1,2))
   lin=(unit*g).sum((1,2))*r
   res[name,r]=dict(linear=abs(lin),actual=abs(z-f),error=abs(z-f-lin),prob=abs(expit(z)-expit(f)),flip=(z>=0)!=(f>=0))
 return res
def probe():
 X=t.tensor(np.load('private/projectedA.npy'),device='cpu')
 rows=[]
 for c in b.centers:
  tr,te=np.flatnonzero(b.groups!=c),np.flatnonzero(b.groups==c)
  sd,mu=t.std_mean(X[tr],dim=(0,1,2));x=((X-mu)/sd.clamp_min(1e-5)).clamp(-6,6)
  for m,s in itertools.product(one+two,seeds):
   net=b.Net(X.size(-1)).eval()
   net.load_state_dict(t.load(P/f'fit_{c}_{s}_{m}.pt',map_location='cpu',weights_only=True))
   with t.no_grad():
    a,v=net(x);w,z,g=parts(a,v)
   o=np.load(P/f'fit_{c}_{s}_{m}.npz')['o']
   W=w.numpy();V=v.numpy();Z=z.numpy()
   for name,ix in [('real',np.arange(120)),('random',np.random.default_rng(721).permutation(120))]:
    def group(t):return t.reshape(len(t),120)[:,ix].reshape(-1,12,10)
    mass=group(W).sum(2);local=group(W*V).sum(2)/mass
    feat=local-local.mean(1,keepdims=True)
    # Source-only common scalar standardization retains relative contrasts.
    feat=feat/max(feat[tr].std(),1e-10)
    model=LogisticRegression(C=.03,max_iter=500).fit(feat[tr],b.y[tr])
    shuffled=[]
    for j in range(12):
     perm=np.random.default_rng(721+j).permutation(te)
     replacement=(local[perm,j]-local[te,j])*mass[te,j]
     shuffled.append(roc_auc_score(b.y[te],o+Z[te]+replacement))
    rows.append(dict(center=c,m=m,s=s,group=name,probe=roc_auc_score(b.y[te],model.decision_function(feat[te])),clean=roc_auc_score(b.y[te],o+Z[te]),shuffle=np.mean(shuffled)))
  del x
 pd.DataFrame(rows).to_csv(D/'probe.csv',index=False)
if __name__=='__main__':probe()
