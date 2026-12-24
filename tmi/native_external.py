"""Additional source-independent external baselines, separate exploratory family."""
import sys
import torch as t
from torch import nn
from torch.nn import functional as F
import native_mil as runner
from native_mil import b,s
from native_stats import read,evaluate,paired,out
import pandas as pd
t.backends.cudnn.enabled=False
class External(nn.Module):
    def __init__(self,d,m):
        super().__init__()
        self.m=m
        if m=='RRTMIL':
            sys.path.insert(0,str(b.stage(201)/'vendor/RRT-MIL'))
            from modules.rrt import RRTMIL
            self.net=RRTMIL(input_dim=d,mlp_dim=256,n_classes=1,region_num=4,n_layers=2,n_heads=8,trans_dim=32,epeg=True)
            self.net.patch_to_emb[0]=nn.Linear(d,256)
        elif m=='ACMIL':
            self.encoder=nn.Sequential(nn.Linear(d,256),nn.ReLU())
            self.a=nn.Sequential(nn.Linear(256,128),nn.Tanh())
            self.b=nn.Sequential(nn.Linear(256,128),nn.Sigmoid())
            self.w=nn.Linear(128,5)
            self.head=nn.Linear(256,1)
            self.branch=nn.ModuleList([nn.Linear(256,1) for _ in range(5)])
        elif m=='DGRMIL':
            sys.path.insert(0,str(b.stage(201)/'vendor/DGR-MIL'))
            from models.dgrmil import DGRMIL
            self.net=DGRMIL(in_features=d,L=256,n_lesion=5,dropout_node=.4,dropout_patch=.1)
            self.register_buffer('step',t.tensor(0))
        else:raise ValueError(m)
    def forward(self,x,y,offset,g,teacher=None):
        x=x.flatten(1,2)
        if self.m=='RRTMIL':return self.net(x).reshape(len(x))+offset,0.
        if self.m=='DGRMIL':
            n=self.net
            u=n.triple_optimizer(x,mode='instances')
            h=n.encoder_instances(u)
            a=n.triple_optimizer(n.lesionRrepresentation,mode='global')
            lesions=n.encoder_globalLesion(t.cat([n.token,a],dim=1))
            q=lesions.expand(len(x),-1,-1).contiguous()
            v=n.crossattention(q,h,h)[0]
            z=n.classifier(n.crossffn(v)[:,0])
            reg=0.
            if self.training:
                with t.no_grad():
                    for k,center in enumerate([n.normalcenter,n.postivecenter]):
                        mask=(y==k).float()
                        mu=(u.mean(1)*mask[:,None]).sum(0)/mask.sum().clamp_min(1)
                        center.lerp_(mu[None],(1-n.m)*(mask.sum()>0).float())
                if self.epoch>=10:
                    norm=F.normalize(a[0].double(),dim=-1)
                    div=-t.logdet(norm@norm.T+1e-10*t.eye(5,device=x.device))
                    tri=F.relu(1-F.cosine_similarity(a[0],n.postivecenter.clone())+F.cosine_similarity(a[0],n.normalcenter.clone())).mean()
                    reg=.1*(tri+div.float())
            return offset+z[:,1]-z[:,0],reg
        h=self.encoder(x)
        att=self.w(self.a(h)*self.b(h)).transpose(1,2)
        if self.training:
            j=att.topk(10).indices
            mask=j.gather(-1,t.rand(j.shape,device=x.device).argsort(-1)[...,:6])
            att=att.scatter(-1,mask,-1e9)
        w=att.softmax(-1)
        bags=w@h
        main=self.head(bags.mean(1)).flatten()+offset
        aux=0.
        if self.training:
            z=t.cat([head(bags[:,k]) for k,head in enumerate(self.branch)],1)+offset[:,None]
            u=F.normalize(w,dim=-1)
            aux=F.binary_cross_entropy_with_logits(z,y[:,None].expand_as(z))+((u@u.transpose(1,2)).sum((1,2))-5).mean()/20
        return main,aux
def execute(m):
    runner.MIL=External
    X=None
    for c in b.centers:
        tr,te,x,_,offset,*_=b.split(b.loadX(),c,'outer')
        for mode in ['oct','all']:
            for seed in s.SEEDS:
                runner.fit(x,tr,te,offset if mode=='all' else t.zeros_like(offset),c,seed,m,'jev_'+mode)
        del x,offset,_
def report(names):
    pred={};pairs=[];budget=[]
    for mode in ['oct','all']:
        tag='jev_'+mode
        for m in ['exact']+names:
            k=tag+'_'+m
            pred[k],r=read(tag,m)
            budget.append(r)
            if m!='exact':pairs.append((tag+'_exact',k))
    c,h,d=evaluate(pred)
    h.to_csv(out/'additional_mil.csv')
    c.to_csv(out/'additional_centers.csv',index=False)
    pd.DataFrame(budget).to_csv(out/'additional_compute.csv',index=False)
    paired(pairs,h,d).to_csv(out/'additional_paired.csv',index=False)
if __name__=='__main__':
    if sys.argv[1]=='report':report(sys.argv[2:])
    else:execute(sys.argv[1])
