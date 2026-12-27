import torch as t
def certify(w,u):
 x=w.double()*u.double()
 F=x.sort(-1).values.cumsum(-1).sum(-2)
 eps=1e-12*(1+x.abs().sum((-1,-2),keepdim=False))[...,None]
 return F>eps,F.abs()<=eps
def prepare(a,v,b,y,c=0):
 w=a.double().flatten(1).softmax(1).view_as(a)
 u=y.double()[:,None,None]*(b.double()[:,None,None]+v.double()-c)
 return w,u
@t.no_grad()
def bisect(w,u,k):
 lo=u.amin((-1,-2));hi=u.amax((-1,-2))
 for _ in range(72):
  r=(lo+hi)/2
  f=(w*(u-r[:,None,None])).topk(k,largest=False).values.sum((-1,-2))
  lo,hi=t.where(f>0,r,lo),t.where(f>0,hi,r)
 return (lo+hi)/2
def worst(w,u,ks,check=True,return_masks=False):
 # B x K x S x T. Re-evaluate the selected subset outside the detached search.
 if check and not ((w>0).all() and t.isfinite(w).all() and t.isfinite(u).all()):raise ValueError('nonpositive weights or nonfinite input')
 W=w[:,None];U=u[:,None]
 with t.no_grad():
  rank=t.arange(w.shape[-1],device=w.device)
  keep=rank<t.tensor(ks,device=w.device)[:,None]
  r=(W*U).sum((-1,-2))/W.sum((-1,-2))
  r=r.expand(-1,len(ks))
  for it in range(40):
   order=(W*(U-r[...,None,None])).argsort(-1)
   mask=t.zeros_like(order,dtype=t.bool).scatter_(-1,order,keep[None,:,None,:].expand_as(order))
   mass=(mask*W).sum((-1,-2))
   nr=(mask*W*U).sum((-1,-2))/mass
   if it>=2 and (abs(nr-r)<=1e-12*(1+abs(nr))).all():break
   r=nr
  else:raise ArithmeticError('Dinkelbach convergence')
 rho=(W*U*mask).sum((-1,-2))/(W*mask).sum((-1,-2))
 return (rho,mask) if return_masks else rho
