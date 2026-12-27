import torch as t
def window(w,u,k,gap=False):
 n=w.size(-1)
 if not 1<=k<=n or not (w>0).all() or not t.isfinite(w+u).all():raise ValueError('invalid bag')
 l=n-k if gap else k
 d=t.arange(n,device=w.device)[None]-t.arange(n-l+1,device=w.device)[:,None]
 m=(((d>=0)&(d<l))^gap).to(w)
 a=(w*u)@m.T;b=w@m.T;r=(w*u).sum((1,2))/w.sum((1,2))
 for _ in range(40):
  j=(a-b*r[:,None,None]).argmin(-1,keepdim=True)
  s=a.gather(-1,j).sum((1,2))/b.gather(-1,j).sum((1,2))
  if (s-r).abs().max()<1e-11:return s
  r=s
 raise ArithmeticError
