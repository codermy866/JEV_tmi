import torch as t
from torch.nn.functional import softplus
def cvar(x,alpha):
 n=len(x)*(1-alpha);rank=t.arange(len(x),device=x.device,dtype=x.dtype)
 return ((n-rank).clamp(0,1)[:,None]*x.sort(0,descending=True).values).sum(0)/n
def excess(w,v,o,y,L,m,teach,gen,k=5):
 vals=[]
 for l in ([3,5,8] if k==0 else [k]):
  mask=t.rand((20,*w.shape),device=w.device,generator=gen).topk(l).indices
  den=w.expand(20,-1,-1,-1).gather(3,mask)
  z=(den*v.expand_as(w).expand(20,-1,-1,-1).gather(3,mask)).sum((2,3))/den.sum((2,3))
  loss=softplus(-y*(o+z))
  ref={14:L.detach(),15:teach,16:softplus(-y*o)}.get(m,L)
  diff=(loss-ref).relu()
  if m in [17,31,32]:diff=cvar(diff,{17:.9,31:.8,32:.95}[m])
  if m==48:diff=loss
  vals.append(diff.mean())
 return t.stack(vals).mean()
