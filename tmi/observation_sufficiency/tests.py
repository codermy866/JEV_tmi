from .solver import *
from .data import *
import itertools as it,time
def run():
 t.manual_seed(71)
 rows=[];grad=[]
 def brute(w,u,k):
  B,S,T=w.shape
  sets=list(it.product(it.combinations(range(T),k),repeat=S))
  mask=t.zeros(len(sets),S,T,dtype=w.dtype).scatter_(-1,t.tensor(sets),1)
  return ((mask*w*u).sum((1,2))/(mask*w).sum((1,2))).min()
 for S,T in it.product([2,3],[3,4,5]):
  a,v=[t.randn(1,S,T,dtype=t.double,requires_grad=True) for i in range(2)]
  h=t.randn(1,dtype=t.double,requires_grad=True)
  w,u=prepare(a,v,h,-t.ones_like(h),.25)
  ks=list(range(1,T+1))
  g=worst(w.cuda(),u.cuda(),ks).cpu()[0]
  assert (g.diff()>=-1e-10).all()
  assert t.equal(certify(w,u)[0][0],g>0)
  for k in ks:
   ref=brute(w,u,k)
   err=max(abs(float(x-ref)) for x in [g[k-1],bisect(w,u,k),worst(w,u,[k])])
   assert err<1e-8
   der=[t.autograd.grad(z,[a,v,h],retain_graph=True) for z in (ref,g[k-1])]
   de=[float(abs(x-y).max()) for x,y in zip(*der)]
   assert max(de)<1e-8
   grad.append(dict(sites=S,frames=T,k=k,a=de[0],v=de[1],base=de[2]))
   rows.append(dict(sites=S,frames=T,k=k,max_error=err))
 def fn(a,v,h):return worst(*prepare(a,v,h,t.ones_like(h)),[1,3,5])
 assert t.autograd.gradcheck(fn,(a,v,h))
 from jev_interval import Net
 net=Net(8).eval().double()
 x=t.randn(2,3,5,8,dtype=t.double)
 def loss():
  a,v=net(x);return fn(a,v,t.zeros(2)).sum()
 p=net.value.weight;idx=(0,7)
 d=t.autograd.grad(loss(),p)[0][idx]
 with t.no_grad():
  v0=p[idx].clone();p[idx]=v0+1e-5;l=loss();p[idx]=v0-1e-5;r=loss();p[idx]=v0
  fd=float(abs(d-(l-r)/2e-5));assert fd<1e-7
 for kind in range(6):
  a=t.zeros(1,3,5,dtype=t.double);v=t.randn_like(a);h=t.zeros(1,dtype=t.double)
  if kind==0:a[0,1,3]=80
  if kind==1:v.fill_(2)
  if kind==2:h+=1e5
  if kind==3:v.zero_()
  if kind==4:v.fill_(1e-15)
  if kind==5:v+=3;h-=3
  w,u=prepare(a,v,h,t.ones_like(h))
  g=worst(w,u,[1,2,3,4,5])
  assert max(abs(float(g[0,k-1]-brute(w,u,k))) for k in range(1,6))<1e-8
  if kind in [3,4]:assert not certify(w,u)[0].any()
 W,V,O,_=read(6,17);i=np.random.default_rng(17).choice(984,128,False)
 a,v,h,y=[t.tensor(q[i],device='cuda',dtype=t.double) for q in [np.log(W),V,O,2*b.y-1]]
 w,u=prepare(a,v,h,y)
 ks=list(range(1,11));r,m=worst(w,u,ks,return_masks=True)
 direct=(a[:,None].masked_fill(~m,-t.inf).flatten(2).softmax(-1)*v[:,None].flatten(2)).sum(2)
 err=float(abs(y[:,None]*(direct+h[:,None])-r).max())
 assert err<1e-8 and (r.diff()>=-1e-9).all() and t.equal(certify(w,u)[0],r>0)
 assert (abs(r[:,4]-bisect(w,u,5))<1e-8).all()
 costs=[]
 for method,fun in [('prefix',lambda:certify(w,u)),('Dinkelbach10',lambda:worst(w,u,ks)),('Dinkelbach5',lambda:worst(w,u,[5])),('MC128',lambda:mc(w,u))]:
  fun();t.cuda.synchronize();t.cuda.reset_peak_memory_stats();start=time.perf_counter()
  for j in range(30):fun()
  t.cuda.synchronize();costs.append(dict(method=method,us_patient=1e6*(time.perf_counter()-start)/30/128,peak_mb=t.cuda.max_memory_allocated()/2**20))
 for name in ['solver_tests','solver_verification']:pd.DataFrame(rows).to_csv(out/(name+'.csv'),index=False)
 for name in ['gradient_tests','gradient_verification']:pd.DataFrame(grad).assign(parameter_fd=fd).to_csv(out/(name+'.csv'),index=False)
 pd.DataFrame(costs).to_csv(out/'complexity.csv',index=False)
 print('PASS',err,fd,flush=True)
def mc(w,u):
 m=t.rand(128,*w.shape,device=w.device).topk(5).indices
 return ((w*u).expand(128,-1,-1,-1).gather(3,m).sum((2,3))/w.expand(128,-1,-1,-1).gather(3,m).sum((2,3))).min(0).values
if __name__=='__main__':run()
