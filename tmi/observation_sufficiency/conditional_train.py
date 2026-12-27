from .conditional_eval import *
from .train import response,dataset
from .conditional_risk import excess
from .directional_influence import penalty,var
from .gradient_projection import blocks,flat,project
from .constrained_learning import dual,constraints
from sklearn.metrics import roc_auc_score
import time,json,hashlib,os
from torch.nn.utils import vector_to_parameters
ck=Path('private/ck')
plan=dest/'preregistered_protocol.yaml'
def fit(x,tr,te,o,name,s,m,teacher=None):
 assert not set(tr)&set(te)
 path=root/(name+'.npz');model=ck/(name+'.pt')
 version=hashlib.sha256(plan.read_bytes()+name.encode()+tr.tobytes()+te.tobytes()+o.cpu().numpy().tobytes()+str(m).encode()).hexdigest()
 if path.exists():
  a=dict(np.load(path));assert a['version']==version and np.array_equal(a['ids'],te) and np.isfinite(a['z']).all() and model.exists()
  return a
 print('start',name,m,flush=True);start=time.time()
 t.manual_seed(s);rng=np.random.default_rng(s);gen=t.Generator(device='cuda').manual_seed(s+723)
 net=b.Net(x.shape[-1]).cuda();opt=t.optim.AdamW(net.parameters(),lr=.00012,weight_decay=.02,fused=True)
 y=t.tensor(2*Y-1,dtype=t.float32,device='cuda')
 trace=[];norms=[];ratio=1.;t.cuda.reset_peak_memory_stats()
 constrained=m in [23,27,58,59,60,61]
 mu=t.tensor([1.,.1],device='cuda')[:1 if m==58 else 2]
 if teacher is None:teacher=t.zeros((984,122),device='cuda')
 for ep in range(20):
  order=rng.permutation(tr);tracker=[]
  for j in range(0,len(tr),64):
   i=order[j:j+64];a,v,w,z=response(net,x[i],-1);h=o[i];sign=y[i]
   L=softplus(-sign*(h+z));full=L.mean();octloss=softplus(-sign*z).mean()
   q=120*w*(v-z[:,None,None]);fv=.1*var(q);teach=teacher[i]
   c=t.zeros(2,device='cuda')
   if m in [5,6]:aux=fv*(5 if m==6 else 1)
   elif m==7:aux=.1*var(120*w*(v-.5*z[:,None,None]))
   elif m==10:aux=softplus(-worst(*prepare(a,v,h,sign),[5])).mean()
   elif m in [13,14,15,16,17,26,31,32,48,62,63,64,65,66,67,68,69]:
    aux={65:.001,66:.003,67:.01,68:.03,69:.3}.get(m,.1)*excess(w,v,h,sign,L,m,teach[:,0],gen,{62:3,63:8,64:0}.get(m,5))
    if m==26:aux=aux+fv
   elif m in [18,19,20,21,22,28,29,30,*range(33,40),54,55,56,57]:
    aux=.1*penalty(q,w,sign,teach[:,2:].reshape_as(q),m,gen)
   elif constrained:
    c=constraints(full,octloss,teach[:,:2].mean(0),{59:0,60:.001,61:.01}.get(m,.005),m==58)
    risk=excess(w,v,h,sign,L,13,teach[:,0],gen)
    aux=risk+(fv if m==27 else 0)+(mu*c).sum()-full
   else:aux=fv
   opt.zero_grad(set_to_none=True)
   custom=m in [24,25,70,71,72,73]
   if custom or (not j and ep in [0,9,19]):
    gc=flat(full,net);gs=flat(aux,net)
    scale=(gs.norm()/gc.norm().clamp_min(1e-10)).detach()
    if m in [10,48,74,75,76,77]:ratio={74:.025,75:.05,76:.1,77:.2}.get(m,.05)/scale.clamp_min(1e-9)
    if not j:trace.append([ep,float(scale),float(ratio),float(full),float(octloss),float(aux),*c.detach().tolist(),*mu.tolist()])
   if custom:
    r=blocks(net)[{70:'attention',71:'value',72:'shared'}.get(m,'all')]
    g=gc+gs
    if m==73:
     rnd=t.randn(gs.shape,device='cuda',generator=gen);g=gc+rnd*(gs.norm()/rnd.norm())
    else:g[r]=project(gc[r],gs[r],m==25)
    for p,u in zip(net.parameters(),g.split([p.numel() for p in net.parameters()])):p.grad=u.view_as(p)
   else:(full+ratio*aux).backward()
   if constrained:mu=dual(mu,c)
   norms.append(t.stack([p.grad.norm() for p in net.parameters()]).norm())
   opt.step()
 elapsed=time.time()-start
 peakgrad=t.stack(norms).max().item();assert peakgrad<1e5
 net.eval()
 with t.no_grad():
  a,v,w,r=response(net,x[te],-1);z=(r+o[te]).cpu().numpy()
  sd=t.cat([response(net,x[i],-1)[3] for i in np.array_split(tr,12)]).std().item()
  assert np.isfinite(z).all()
  tmp=model.with_suffix('.tmp.pt');t.save(net.state_dict(),tmp);tmp.replace(model)
  tmp=path.with_suffix('.tmp.npz')
  np.savez(tmp,ids=te,off=o[te].cpu().numpy(),w=w.cpu().numpy(),v=v.cpu().numpy(),z=z,sd=sd,version=version,seed=s,method=m,seconds=elapsed,start=start,end=time.time(),peak=t.cuda.max_memory_allocated()/2**20,params=sum(p.numel() for p in net.parameters()),grad=peakgrad,trace=np.array(trace))
  tmp.replace(path)
 print('done',name,round(elapsed,2),flush=True)
 return dict(np.load(path))
def old_inner(c,h,s):
 d=dict(np.load(cache/f'inner_{c}_{h}_{s}_6.npz'))
 d['w']=softmax(d['a'].reshape(len(d['a']),-1),1).reshape(d['a'].shape)
 return d
def teacher(X,tr,c,h,mode,tag):
 a=np.zeros((984,122),np.float32);got=[]
 for held in b.centers:
  if held in [c,h]:continue
  i=tr[b.groups[tr]==held]
  if h=='outer' and mode=='all' and tag=='projectedA':d=old_inner(c,held,17)
  else:
   u=tr[b.groups[tr]!=held];sd,mu=t.std_mean(X[u],dim=(0,1,2));x=((X-mu)/sd.clamp_min(1e-5)).clamp(-6,6)
   prior=np.zeros(984)
   if mode=='all':
    pre=b.joblib.load(b.stage(200)/'private/fold_features'/c/'outer.joblib')['anchor']['prior']['preprocess']
    def predict(train,test):
     arr=b.clone(pre).fit(b.clinical.iloc[train]).transform(b.clinical)
     if hasattr(arr,'toarray'):arr=arr.toarray()
     z=np.column_stack([arr,np.load('private_colpo.npy')]);z=b.StandardScaler().fit(z[train]).transform(z)
     prior[test]=b.fit_lr(z,train,test)
    predict(u,i)
    for l,r in b.StratifiedKFold(5,shuffle=True,random_state=416).split(u,Y[u]):predict(u[l],u[r])
   d=fit(x,u,i,t.tensor(prior,dtype=t.float32,device='cuda'),f'teacher_{tag}_{mode}_{c}_{h}_{held}',17,5)
   del x
  assert np.array_equal(i,d['ids']);got.extend(i)
  y=2*Y[i]-1;r=d['z']-d['off']
  a[i,0]=np.logaddexp(0,-y*d['z']);a[i,1]=np.logaddexp(0,-y*r)
  a[i,2:]=(y[:,None,None]*(d['v']-r[:,None,None])).reshape(len(i),120)
 assert sorted(got)==sorted(tr)
 return t.tensor(a,device='cuda')
