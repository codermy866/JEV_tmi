from .subspace import *
def check(g):
 u,v=split(g);sq=lambda a:a.square().sum((1,2))
 errors=[g.sum((1,2)),split(u)[0]-u,split(v)[1]-v,split(v)[0],g-u-v,sq(g)-sq(u)-sq(v),(120*g).var(2,unbiased=False).mean(1)-120*sq(u),(g*u).sum((1,2))/sq(u).sqrt()-sq(u).sqrt()]
 return max(float(x.abs().max()) for x in errors)
def run():
 t.set_default_dtype(t.double);t.manual_seed(721);t.set_num_threads(1)
 a,v=t.randn(2,16,12,10);g=parts(a,v)[2];assert check(g)<1e-10
 t.testing.assert_close(g,parts(a,v+3)[2])
 B=basis();R=t.eye(120)-B@B.T-t.ones(120,120)/120
 t.testing.assert_close(R,R.T);t.testing.assert_close(R@R,R);assert t.linalg.matrix_rank(R)==108 and (R.sum(1).abs().max()<1e-10)
 small=t.randn(2,4);small-=small.mean()
 for k in range(1,5):
  h=t.tensor(list(itertools.combinations(range(4),k)))
  vals=small[:,h].sum(-1)*4/k
  t.testing.assert_close((vals[0,:,None]+vals[1]).square().mean(),(small-small.mean(1,keepdim=True)).square().sum()*4*(4-k)/(3*k))
 for k in range(1,11):
  h=t.tensor(list(itertools.combinations(range(10),k)))
  A=(g[:,:,h].sum(-1)*10/k)
  t.testing.assert_close(A.var(2,unbiased=False).sum(1),(10-k)/(108*k)*(120*g).var(2,unbiased=False).mean(1))
 w,v,o=load('R4',17);w=t.tensor(w);v=t.tensor(v)
 g=parts(w.log(),v)[2];err=check(g);assert err<1e-10
 vals=[]
 for _ in range(1500):
  u,_=split(g.flatten(1)[:,t.randperm(120)].reshape_as(g))
  vals.append(float((u.square().sum((1,2))/g.square().sum((1,2))).mean()))
 se=np.std(vals,ddof=1)/np.sqrt(len(vals))
 assert abs(np.mean(vals)-108/119)<5*se
 net=b.Net(8).double().eval();x=t.randn(5,12,10,8)
 def fun():
  a,v=net(x);w,z,g=parts(a,v)
  return (120*g).var(2,unbiased=False).mean(),120*split(g)[0].square().sum((1,2)).mean()
 f,h=fun();p=list(net.parameters());d=t.autograd.grad(f,p,retain_graph=True);e=t.autograd.grad(h,p)
 ge=max(float((i-j).abs().max()) for i,j in zip(d,e))
 with t.no_grad():
  q=net.value.weight;u=q[0,1].item();q[0,1]=u+1e-5;l=fun()[0];q[0,1]=u-1e-5;r=fun()[0];q[0,1]=u
  fd=abs(float((l-r)/2e-5-d[-2][0,1]))
 assert ge<1e-10 and fd<1e-7
 pd.DataFrame([dict(error=err,gradient=ge,fd=fd,rank=108,permutations=len(vals),mean=np.mean(vals),expected=108/119,se=se)]).to_csv(D/'tests.csv',index=False)
if __name__=='__main__':run()
