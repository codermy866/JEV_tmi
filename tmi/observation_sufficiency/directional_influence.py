import torch as t
def var(x):return x.var(-1,unbiased=False).mean()
def quadratic(q,d,pdp):
 if pdp:return (d*(q-q.mean(-1,keepdim=True)).square()).mean()
 return var(q*d.sqrt())
def penalty(q,w,y,teacher,m,gen):
 u=y[:,None,None]*q
 d=t.where(teacher.detach()>0,.4,1.6).to(q)
 if m in [21,28,29,30,33,34,35]:
  if m==29:d=.4+1.2*(t.rand(q.shape,device=q.device,generator=gen)>.5).to(q)
  if m==33:d=d.flatten(1)[:,t.randperm(120,device=q.device,generator=gen)].reshape_as(q)
  if m==34:return .9*(d*q.square()).mean()
  if m==30:
   # Orthogonal Householder reflection of the block centering projector.
   a=(q*d.sqrt()).flatten(1)
   h=t.randn(120,generator=t.Generator().manual_seed(721)).to(q);h=h/h.norm()
   return var((a-2*(a@h)[:,None]*h).reshape_as(q))
  if m==35:d=t.ones_like(q)
  return quadratic(q,d,m==21)
 if m==22:u=q*t.where(t.rand(q.shape,device=q.device,generator=gen)>.5,1.,-1.)
 if m==36:u=u/(1-w).clamp_min(1e-8)
 if m==37:return var(u.abs())
 a,b={18:(1,0),19:(0,1),38:(1,1),39:(1.6,.4),54:(2/3,4/3),55:(2/9,16/9),56:(4/3,2/3),57:(16/9,2/9)}.get(m,(.4,1.6))
 return a*var(u.relu())+b*var((-u).relu())
