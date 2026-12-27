import torch as t
def dual(mu,c,lr=.05):
 return (mu+lr*c.detach()).clamp_min(0)
def constraints(full,octloss,ref,eps,relative=False):
 c=t.stack([full-ref[0],octloss-ref[1]])-eps
 return c[:1] if relative else c
