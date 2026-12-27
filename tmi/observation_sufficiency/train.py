from .data import *
from .solver import *
import hashlib,json,sys,time,os
from torch.nn import functional as F
from sklearn.metrics import roc_auc_score
from study import stage
plan=json.loads((out/'preregistered_protocol.yaml').read_text())
grid=plan['methods']
sig=hashlib.sha256(b''.join(Path(f).read_bytes() for f in [__file__,'observation_sufficiency/solver.py','structured_base.py','jev_interval.py','study.py','private/logs/hash',out/'preregistered_protocol.yaml'])).digest()
def response(net,x,m):
 a,v=net(x)
 if m in [3,4]:a=a*0
 w=a.flatten(1).softmax(1).view_as(a)
 return a,v,w,(w*v).sum((1,2))
def terms(a,v,w,z,h,y,m,gen):
 sign=2*y-1
 full=F.softplus(-sign*(z+h)).mean()
 q=120*w*(v-z[:,None,None])
 reg=full*0
 if m in [6,7,22,23,24,27,51,52]:reg=(.5 if m==7 else .1)*q.var(-1,unbiased=False).mean()
 if m==4:reg=.1*v.var(-1,unbiased=False).mean()
 if m in [2,4,6,7]:return full,reg
 if m in [28,29]:
  return full,.1*w.flatten(1).topk(1 if m==28 else 5).values.sum(1).mean()
 if m==30:return full,.1*F.relu(.5-sign*(h+z)).mean()
 if m==36:return full,.1*z.square().mean()
 if m==37:return full,.1*F.softplus(-sign*z).mean()
 if m in [12,13,14,15,16,27,38]:
  if m in [15,16]:
   scores=w if m==15 else sign[:,None,None]*q
   mask=t.ones_like(w).scatter_(-1,scores.detach().topk(5).indices,0.)[None]
  else:
   n={12:1,27:1,38:4}.get(m,16)
   scores=t.rand((n,*w.shape),device=w.device,generator=gen)
   mask=t.zeros_like(scores).scatter_(-1,scores.topk(5).indices,1.)
  sub=(mask*w*v).sum((-2,-1))/(mask*w).sum((-2,-1))
  loss=F.softplus(-sign*(h+sub))
  if m in [14,38]:loss=loss.max(0).values
  return full,reg+(.1*loss.mean() if m not in [12,27] else .5*(loss.mean()-full))
 ks=[5] if m in [17,22] else list(range(1,11)) if m==50 else [5,6,7,8,9] if m==51 else [2,5,8]
 W,U=prepare(a,v,h,sign)
 if m in [25,42]:
  perm=t.randperm(120,device=w.device,generator=gen) if m==25 else t.randperm(120,generator=t.Generator().manual_seed(721))
  W,U=[x.flatten(1)[:,perm].reshape_as(x) for x in [W,U]]
 if m==26:W,U,ks=W.flatten(1)[:,None],U.flatten(1)[:,None],[12*k for k in ks]
 r=worst(W,U,ks,check=False)
 vals=F.softplus(-r)
 if m in [19,24,52]:vals=t.sigmoid(-r/(.5 if m==52 else .25))
 if m==20:vals=F.relu(.25-r)
 if m==21:vals=vals-full
 if m in [50,51]:
  wt=t.tensor(ks,device=w.device,dtype=r.dtype)
  if m==50:wt=1/wt
  vals=vals*wt/wt.mean()
 return full,reg+{50:.03,51:.3,52:.03}.get(m,.1)*vals.mean()
def fit(X,tr,te,off,name,idx,seed,m):
 dest=cache/(name+'.npz')
 version=hashlib.sha256(sig+name.encode()+str(m).encode()+tr.tobytes()+te.tobytes()+off.cpu().numpy().tobytes()+idx).hexdigest()
 if dest.exists():
  with np.load(dest) as f:
   assert str(f['version'])==version and np.array_equal(te,f['ids']) and np.isfinite(f['z']).all()
   return float(f['auc']),float(f['cert'])
 start=time.time();print('START',name,m,os.getpid(),time.ctime(),flush=True)
 t.manual_seed(seed);rng=np.random.default_rng(seed)
 net=b.Net(X.shape[-1]).cuda()
 gen=t.Generator(device='cuda').manual_seed(seed+723)
 opt=t.optim.AdamW(net.parameters(),lr=.00012,weight_decay=.02,fused=True)
 y=t.tensor(b.y,dtype=t.float32,device='cuda')
 losses=[];norms=[];t.cuda.reset_peak_memory_stats()
 for ep in range(20):
  order=rng.permutation(tr)
  for j in range(0,len(tr),64):
   i=order[j:j+64]
   full,aux=terms(*response(net,X[i],m),off[i],y[i],m,gen)
   if not ep and not j:
    def gn(l):return t.stack([g.norm() for g in t.autograd.grad(l,list(net.parameters()),retain_graph=True,allow_unused=True) if g is not None]).norm().item()
    init=gn(aux)/max(gn(full),1e-10)
   loss=full+aux;losses.append(loss.detach())
   opt.zero_grad(set_to_none=True);loss.backward()
   norms.append(t.stack([p.grad.norm() for p in net.parameters() if p.grad is not None]).norm())
   opt.step()
 assert t.isfinite(t.stack(losses)).all() and t.stack(norms).max()<1e5
 elapsed=time.time()-start
 net.eval()
 with t.no_grad():
  a,v,w,r=response(net,X[te],m);z=(r+off[te]).cpu().numpy()
  sd=t.cat([response(net,X[i],m)[3] for i in np.array_split(tr,12)]).std().item()
  ca=float(certify(*prepare(a,v,off[te],2*y[te]-1))[0][:,4].double().mean())
  auc=roc_auc_score(b.y[te],z)
  assert np.isfinite(z).all()
  tmp=dest.with_suffix('.tmp.npz')
  np.savez(tmp,version=version,ids=te,a=a.cpu().numpy(),v=v.cpu().numpy(),z=z,off=off[te].cpu().numpy(),sd=sd,cert=ca,auc=auc,method=m,seed=seed,start=start,end=time.time(),seconds=elapsed,peak=t.cuda.max_memory_allocated()/2**20,init=init,grad=t.stack(norms).max().item())
  tmp.replace(dest)
 print('DONE',name,round(elapsed,2),flush=True)
 return auc,ca
def dataset(tag):
 p=b.BASE/'frame_hidden.npy' if tag=='jev' else Path('private/'+tag+'.npy')
 h=hashlib.sha256()
 with p.open('rb') as f:
  for x in iter(lambda:f.read(2**22),b''):h.update(x)
 return t.tensor(np.load(p),device='cuda',dtype=t.float32),h.digest()
def select(X,idx,c):
 rows=[]
 active=[6]+grid
 for seed in seeds:
  for held in b.centers:
   if held==c:continue
   tr,te,x,_,off,*_=b.split(X,c,held)
   for m in active:
    auc,ca=fit(x,tr,te,off,f'inner_{c}_{held}_{seed}_{m}',idx,seed,m)
    rows.append(dict(outer=c,held=held,seed=seed,m=m,auc=auc,ca=ca))
   del x
  df=pd.DataFrame(rows)
  g=df[df.m.isin(active)].groupby('m')[['auc','ca']].mean()
  g['ok']=g.auc>=g.loc[6,'auc']-.005
  g['obj']=np.where(g.ok,g.ca,g.auc)
  rank=g.drop(6).sort_values(['ok','obj','auc'],ascending=False)
  if seed==17:
   shortlist=rank.head(8).index.tolist()
   active=[6]+shortlist[:3]
 sel=int(rank.index[0])
 df.to_csv(out/f'inner_{c}.csv',index=False)
 record=dict(selected=sel,shortlist=shortlist,confirmed=active,auc=float(g.auc[sel]-g.auc[6]),ca=float(g.ca[sel]-g.ca[6]))
 dest=cache/f'lock_{c}.json';dest.write_text(json.dumps(record))
 print('LOCK',c,record,flush=True)
def run(device,phase,tag):
 X,idx=dataset(tag)
 if phase=='inner':
  for c in b.centers[device::2]:select(X,idx,c)
  return
 for c in b.centers:
  locked=json.loads((cache/f'lock_{c}.json').read_text())['selected']
  tr,te,x,_,off,*_=b.split(X,c,'outer')
  modes=['all','oct'] if tag=='projectedA' else ['all']
  methods=[*range(12,31),36,37,38,42,40,6] if tag=='projectedA' else [2,4,6,7,12,14,40,23]
  for m in methods[device::2] if tag=='projectedA' else methods:
   for mode in modes:
    for s in seeds:
     fit(x,tr,te,off if mode=='all' else t.zeros_like(off),f'{tag}_{mode}_{c}_{s}_{m}',idx,s,locked if m==40 else m)
  del x
if __name__=='__main__':run(int(sys.argv[1]),sys.argv[2],sys.argv[3] if len(sys.argv)>3 else 'projectedA')
