from .matched_regularizers import *
def run():
 while t.cuda.mem_get_info()[0]<12*2**30:time.sleep(15)
 X=t.tensor(np.load('private/projectedA.npy'),device='cuda',dtype=t.float32)
 y=t.tensor(b.y,dtype=t.float32,device='cuda');B=basis().float().cuda()
 rows=[]
 for c in b.centers:
  tr,te,x,_,o,*_=b.split(X,c,'outer')
  for s in seeds:
   t.manual_seed(s);net=b.Net(x.size(-1)).cuda()
   coef={m:float(np.load(P/f'fit_{c}_{s}_{m}.npz')['coef']) for m in one+two}
   for j,i in enumerate(np.random.default_rng(s).permutation(tr)[:192].reshape(3,64)):
    a,v=net(x[i]);base=norm(ce(parts(a,v)[1]+o[i],y[i]),net)
    for m in one+two:
     ratio=float(norm(reg(m,a,v,B,perm(0)),net)/base)
     rows.append(dict(center=c,seed=s,batch=j,m=m,raw=.1*ratio,matched=coef[m]*ratio))
  del x
 frame=pd.DataFrame(rows);frame.to_csv(D/'initial.csv',index=False)
 r=frame.groupby(['center','seed','m']).matched.mean().unstack()
 print('max gap',float((r.max(1)-r.min(1)).max()))
if __name__=='__main__':run()
