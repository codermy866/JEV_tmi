from .si_post import *
from .correction_analysis import avg
def run_scale():
 rows=[]
 for m in [5,10,13,20,21,23,24,26,27,28,29,30,45,48,50,51]:
  for s in seeds:
   w,v,o=assemble(m,s,'projectedA','all')
   factor=np.ones(len(o))
   for c in b.centers:
    k=locked(c)['research' if m==50 else 'deployment'] if m in [50,51] else m
    ref=float(np.load(cache/f'projectedA_all_{c}_{s}_6.npz')['sd'])
    sd=float(np.load(cache/f'projectedA_all_{c}_{s}_{hist[k]}.npz')['sd']) if k in [5,45] else float(np.load(root/f'projectedA_all_{c}_{s}_{k}.npz')['sd']) if k!=7 else float(pd.read_csv('results/centering/manifest.csv').query('family=="V" and arm=="half" and mode=="all" and seed==@s and center==@c').source_sd.item())
    factor[b.groups==c]=ref/sd
   for kind,scale in [('raw',np.ones(984)),('matched',factor)]:
    a=metrics(*[t.tensor(x,dtype=t.double,device='cuda') for x in [w,v*scale[:,None,None],o,2*Y-1]],[5],512,False)
    for c in b.centers:
     i=b.groups==c;ok=(a['z']>=0)==Y;bad=(o>=0)!=Y
     rows.append(dict(m=m,seed=s,center=c,kind=kind,scale=scale[i].mean(),harm=a['harm'][i].mean(),benefit=a['benefit'][i].mean(),correction=ok[i&bad].mean(),stableFN=(~ok[i&(Y==1)]&a['co'][i&(Y==1),4]).mean(),**scalar(Y[i],a['z'][i])))
 pd.DataFrame(rows).to_csv(dest/'scale_controls.csv',index=False)
if __name__=='__main__':run_scale()
