import torch as t
def project(c,s,pc=False):
 dot=c@s
 neg=dot.clamp_max(0)
 return c+s-neg*c/((c@c)+1e-20)-(neg*s/((s@s)+1e-20) if pc else 0)
def flat(l,net):
 return t.cat([g.flatten() for g in t.autograd.grad(l,list(net.parameters()),retain_graph=True)])
def blocks(net):
 j=0;d={}
 for name,m in [('shared',net.proj),('attention',net.att),('value',net.value)]:
  end=j+sum(p.numel() for p in m.parameters());d[name]=slice(j,end);j=end
 return {'all':slice(0,j),**d}
def probe():
 from .train import dataset,b,response,terms,np,pd,Path
 x,_=dataset('projectedA');y=t.tensor(b.y,device='cuda',dtype=t.float32)
 rows=[]
 for c in b.centers:
  tr,te,X,_,o,*_=b.split(x,c,'outer')
  for m in [6,7,17]:
   t.manual_seed(17);rng=np.random.default_rng(17);net=b.Net(X.shape[-1]).cuda()
   opt=t.optim.AdamW(net.parameters(),lr=.00012,weight_decay=.02,fused=True)
   for e in range(20):
    for j,i in enumerate(np.array_split(rng.permutation(tr),int(np.ceil(len(tr)/64)))):
     args=(*response(net,X[i],m),o[i],y[i])
     full,aux=terms(*args,m,None)
     if e in [0,9,19]:
      a=flat(full,net)
      for k in [6,17,18]:
       g=flat(terms(*args,k,None)[1]*(5 if k==6 and m==7 else 1),net)
       for name,r in blocks(net).items():
        u,v=a[r],g[r];dot=float(u@v)
        rows.append(dict(outer=c,m=m,epoch=e+1,batch=j,reg=k,block=name,cls=float(u.norm()),aux=float(v.norm()),dot=dot,cos=dot/float(u.norm()*v.norm()+1e-20),conflict=int(dot<0)))
     opt.zero_grad();(full+aux).backward();opt.step()
   print(c,m,flush=True)
   t.save(net.state_dict(),f'private/ck/probe_{c}_{m}.pt')
   pd.DataFrame(rows).to_csv('results/selective_invariance/08_gradient_conflict.csv',index=False)
if __name__=='__main__':probe()
