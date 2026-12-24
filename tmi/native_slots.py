"""Per-site input [site, frame, token, dimension]. Exactness stops before decoding."""
import itertools
import torch as t
from torch import nn
from torch.nn import functional as F
from torch.utils.checkpoint import checkpoint

class Slot(nn.Module):
    def __init__(self,d=5120,rank=8,mode='moment'):
        super().__init__()
        self.mode=mode
        self.w=nn.Linear(d,1,bias=False)
        self.down=nn.Linear(d,rank,bias=False)
        self.up=nn.Linear(rank,d,bias=False)
        nn.init.zeros_(self.up.weight)
        nn.init.zeros_(self.w.weight)

    def forward(self,x):
        mu=x.mean(-3)
        if self.mode=='mean':return mu
        a=self.w(x).softmax(-3)
        z=mu+((a-1.0/x.shape[-3])*x).sum(-3)
        if self.mode=='attention':return z
        variance=(a*(x-z.unsqueeze(-3)).square()).sum(-3)
        return z+self.up(F.gelu(self.down(variance)))

    def penalty(self,x,chunk=8,kind='exact',k=5):
        s,n,p,d=x.shape
        ref=self(x)
        if kind=='variance':return x.var(1,unbiased=False).mean()
        if kind=='mc':
            idx=t.rand(s,n,device=x.device).argsort(1)[:,:k]
            return (self(x[t.arange(s,device=x.device)[:,None],idx])-ref).square().mean()
        subsets=t.combinations(t.arange(n,device=x.device),r=k)
        def part(x,r,ix):
            return (self(x[:,ix])-r[:,None]).square().sum()
        loss=0.
        for ix in subsets.split(chunk):
            loss=loss+checkpoint(part,x,ref,ix,use_reentrant=False)
        return loss/(s*p*d*len(subsets))

def test():
    t.manual_seed(17)
    for rank in [8,16,32]:
        net=Slot(6,rank).double()
        x=t.randn(2,4,3,6,dtype=t.double,requires_grad=True)
        t.testing.assert_close(net(x),x.mean(1))
        nn.init.normal_(net.up.weight,std=.05)
        nn.init.normal_(net.w.weight,std=.05)
        full=net(x)
        brute=t.stack([(net(x[:,list(ix)])-full).square().mean() for ix in itertools.combinations(range(4),2)]).mean()
        r=net.penalty(x,chunk=2,k=2)
        t.testing.assert_close(r,brute)
        params=[x,*net.parameters()]
        grad=t.autograd.grad(r,params)
        for g,v in zip(grad,t.autograd.grad(brute,params)):t.testing.assert_close(g,v)
        with t.no_grad():
            for u,g in zip(params,grad):
                delta=t.randn_like(u)
                u.add_(delta,alpha=1e-6)
                a=net.penalty(x,2,k=2)
                u.add_(delta,alpha=-2e-6)
                b=net.penalty(x,2,k=2)
                u.add_(delta,alpha=1e-6)
                t.testing.assert_close((a-b)/2e-6,(g*delta).sum(),atol=1e-8,rtol=1e-6)
        v=t.randn(2,10,3,6,dtype=t.double)
        net.mode='mean'
        t.testing.assert_close(net.penalty(v),v.var(1,unbiased=False).mean()/9)
        print('PASS',rank)
if __name__=='__main__':test()
