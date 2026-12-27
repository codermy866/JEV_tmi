from .stats import *
import time
def run():
 t.manual_seed(43)
 rows=[]
 w,v,o,_=read(6,17)
 W,U=[t.tensor(x,device='cuda',dtype=t.double) for x in [w,(2*Y-1)[:,None,None]*(v+o[:,None,None])]]
 def mc(w,u,n):
  m=t.rand(n,*w.shape,device=w.device).topk(5).indices
  return ((w*u).expand(n,-1,-1,-1).gather(3,m).sum((2,3))/w.expand(n,-1,-1,-1).gather(3,m).sum((2,3))).min(0).values
 exact=worst(W,U,[5])[:,0]
 for n in [0,-1,4,16,24,32,64,128,192,256]:
  def fn(w,u):
   if n==0:return certify(w,u)[0][:,4]
   if n==-1:return worst(w,u,[5])[:,0]
   return mc(w,u,n)
  y=t.cat([fn(w,u) for w,u in zip(W.split(128),U.split(128))])
  if n>0:assert (y>=exact-1e-10).all()
  t.cuda.synchronize();cost=[]
  for j in range(5):
   st=time.perf_counter()
   for i in range(20):fn(W[:128],U[:128])
   t.cuda.synchronize();cost.append(1e6*(time.perf_counter()-st)/2560)
  rows.append(dict(n=n,us=np.median(cost),missed=int(((y>0)&(exact<=0)).sum()),gap=float((y-exact).mean()) if n else np.nan))
 pd.DataFrame(rows).to_csv(out/'mc_cost.csv',index=False)
if __name__=='__main__':run()
