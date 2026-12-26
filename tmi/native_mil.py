"""Opt-in from tmi/: python native_mil.py projectedA si_fullvar kl_spatial kl_spatial_si
Controls: kl_identity kl_site kl_shuffled global_matched random_fullvar
Fixed outer comparisons. Source-fitted offsets. No outer model selection."""
import sampling_extra as ex,hashlib,subprocess
import os,sys,time,copy
from pathlib import Path
import numpy as np
import torch as t
from torch import nn
from torch.nn import functional as F
from sampling_operator import METHODS, SamplingHead, cache_root
import structured_base as b
import site_budget as s
from structured_features import MoE
os.umask(0o077)
root=Path('private/mil')
root.mkdir(exist_ok=True)
basic=['uniform','ABMIL','uniform_reg','fullvar','exact']
extra=['max','CLAM','DSMIL','DTFD','TransMIL','MAMMOTH','ASMIL_ema']
class MIL(b.Net):
    def __init__(self,d,m):
        super().__init__(d)
        self.m=m
        if m in ex.EXTRA:ex.setup(self,m)
        if m in METHODS:self.sampling=SamplingHead(m)
        if m=='MAMMOTH':self.proj[0]=MoE()
        if m=='DSMIL':
            self.query=nn.Linear(256,64)
            self.bag=nn.Linear(256,1)
        if m=='CLAM':
            self.ins=nn.ModuleList([nn.Linear(256,2) for _ in range(2)])
            self.gate=nn.Linear(256,64)
            self.att[2]=nn.Linear(64,2)
        if m=='DTFD':
            self.top=nn.Sequential(nn.Linear(256,64),nn.Tanh(),nn.Linear(64,1))
            self.head=nn.Linear(256,1)
        if m=='TransMIL':
            sys.path.insert(0,str(b.stage(201)/'vendor/RRT-MIL'))
            from modules.transmil import TransLayer,PPEG,TransMIL
            self.cls_token=nn.Parameter(t.randn(1,1,256)*1e-6)
            self.layer1=TransLayer(dim=256)
            self.layer2=TransLayer(dim=256)
            self.pos_layer=PPEG(dim=256)
            self.norm=nn.LayerNorm(256)
            self._fc1=nn.Identity()
            self._fc2=nn.Linear(256,1)
            self.trans=TransMIL.forward
            t.backends.cudnn.enabled=False
    def forward(self,x,y,offset,g,teacher=None):
        m=self.m
        h=self.proj(x)
        v=self.value(h).squeeze(-1)
        a=self.att(h).squeeze(-1)
        flat=h.flatten(1,2)
        reg=0.
        if m in ex.EXTRA:z,reg=ex.extra(self,m,a,v,x)
        elif m in METHODS:z,reg=self.sampling(a,v)
        elif m=='TransMIL':z=self.trans(self,flat).flatten()
        elif m=='max':z=v.flatten(1).amax(1)
        elif m=='DSMIL':
            q=self.query(flat)
            hi,j=v.flatten(1).max(1)
            w=(q*q[t.arange(len(x)),j,None]).sum(-1).div(8).softmax(-1)
            bag=self.bag((flat*w[...,None]).sum(1)).flatten()
            z=(bag+hi)/2
            reg=.5*(F.binary_cross_entropy_with_logits(offset+bag,y)+F.binary_cross_entropy_with_logits(offset+hi,y))-F.binary_cross_entropy_with_logits(offset+z,y)
        elif m=='CLAM':
            a=self.att[2](self.att[1](self.att[0](flat))*self.gate(flat).sigmoid()).transpose(1,2)
            w=a.softmax(2)
            self.out=self.value(w@flat).squeeze(-1)
            z=self.out[:,1]-self.out[:,0]
            if self.training:
                for k in range(2):
                    idx=t.cat([w[:,k].topk(8).indices,(-w[:,k]).topk(8).indices],1)
                    logits=self.ins[k](flat.gather(1,idx[...,None].expand(-1,-1,256)))
                    target=(t.arange(16,device=x.device)<8).long().expand(len(x),16)
                    reg=reg+.3*(F.cross_entropy(logits.transpose(1,2),target,reduction='none').mean(1)*(y==k)).mean()
        elif m=='DTFD':
            w=a.softmax(2)
            bags=(h*w[...,None]).sum(2)
            sub=self.value(bags).squeeze(-1)
            z=self.head((bags*self.top(bags).softmax(1)).sum(1)).flatten()
            reg=F.binary_cross_entropy_with_logits(sub+offset[:,None],y[:,None].expand_as(sub))
        elif m in ['fullvar','ABMIL','MAMMOTH','ASMIL_ema']:
            w,z=b.pool(a,v)
            if m=='fullvar':reg=b.penalty(w,v,z,'fullvar',None,None)
            if teacher is not None:
                with t.no_grad():
                    att=teacher.att(teacher.proj(x)).flatten(1).softmax(1)
                    t._foreach_lerp_(list(teacher.parameters()),list(self.parameters()),.001)
                reg=-(att*a.flatten(1).log_softmax(1)).mean()
        else:
            z=s.readout(m,a,v)
            if self.training:reg=s.regularizer(m,a,v,self.ix,g)
        return offset+z,reg

def fit(x,tr,te,offset,c,seed,m,tag):
    dest=cache_root(root,m)/f'{tag}_{c}_{seed}_{m}.npz'
    dest.parent.mkdir(exist_ok=True)
    version=hashlib.sha256(b''.join(Path(f).read_bytes() for f in ['native_mil.py','sampling_operator.py','sampling_extra.py','structured_base.py','site_budget.py','jev_interval.py','study.py'])+Path('private/logs/hash').read_bytes()+tr.tobytes()+te.tobytes()+b.y.tobytes()+dest.name.encode()+os.environ['SF_BASE'].encode()).hexdigest()
    print('START',dest.name,os.getpid(),flush=True)
    if dest.exists():
        with np.load(dest) as f:assert str(f['version'])==version and len(f['z'])==len(te) and np.array_equal(te,f['ids']) and np.isfinite(f['z']).all()
        return
    t.manual_seed(seed)
    rng=np.random.default_rng(seed)
    g=t.Generator(device='cuda').manual_seed(seed+612)
    net=MIL(x.size(-1),m).cuda()
    net.ix=s.indices(5,'cuda')
    teacher=copy.deepcopy(net).eval().requires_grad_(False) if m=='ASMIL_ema' else None
    opt=t.optim.AdamW(net.parameters(),lr=.00012,weight_decay=.02,fused=True)
    y=t.tensor(b.y,dtype=t.float32,device='cuda')
    t.cuda.synchronize()
    start=time.time()
    norms=[];losses=[]
    for ep in range(20):
        net.epoch=ep
        ids=rng.permutation(tr)
        for j in range(0,len(ids),64):
            i=ids[j:j+64]
            z,r=net(x[i],y[i],offset[i],g,teacher)
            loss=F.binary_cross_entropy_with_logits(z,y[i])+r
            losses.append(loss.detach())
            opt.zero_grad(set_to_none=True)
            loss.backward()
            norms.append(t.stack([p.grad.detach().norm() for p in net.parameters() if p.grad is not None]).norm())
            opt.step()
    assert t.isfinite(t.stack(losses)).all()
    assert t.isfinite(t.stack(norms)).all()
    train=time.time()-start
    net.eval()
    t.cuda.reset_peak_memory_stats()
    start=time.time()
    with t.no_grad():
        z=t.cat([net(x[i],y[i],offset[i],g)[0] for i in np.array_split(te,4)]).cpu().numpy()
    assert np.isfinite(z).all()
    elapsed=time.time()-start
    info={}
    if tag.startswith('projectedA_') and m not in extra+['ACMIL','DGRMIL','RRTMIL']:
        with t.no_grad():
            h=net.proj(x[te])
            info=dict(a=net.att(h).squeeze(-1).cpu().numpy(),v=net.value(h).squeeze(-1).cpu().numpy(),off=offset[te].cpu().numpy())
    tmp=dest.with_suffix('.tmp.npz')
    np.savez(tmp,z=z,ids=te,train=train,infer=elapsed,version=version,grad=t.stack(norms).mean().item(),**info,mem=t.cuda.max_memory_allocated()/2**20,params=sum(p.numel() for p in net.parameters()))
    tmp.replace(dest)
    print(dest.name,round(train,2),flush=True)
if __name__=='__main__':
    tag=sys.argv[1]
    import fcntl
    lock=(root/(tag+'_'+','.join(sys.argv[2:])+'.lock')).open('a')
    fcntl.flock(lock,fcntl.LOCK_EX)
    X=b.loadX() if tag=='jev' else t.tensor(np.load('private/'+tag+'.npy'),device='cuda',dtype=t.float32)
    for c in b.centers:
        tr,te,x,_,off,*_=b.split(X,c,'outer')
        for m in (sys.argv[2:] or basic):
            for mode in ['oct','all']:
                for seed in s.SEEDS:
                    fit(x,tr,te,off if mode=='all' else t.zeros_like(off),c,seed,m,tag+'_'+mode)
