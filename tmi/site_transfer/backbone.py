"""Outer-only confirmation for the two fixed candidate corrections; no operating cutoffs."""
from .residual import shifts
from .models import source_data
from .train import b,t,np,sys,seeds,P,D,Path,time
from .select import pd,scalar
from observation_sufficiency import train as ot
from operating.statistics import avg,loss,auc,midpoint
from sampling_stats import adjust,interval
from jacobian_subspace.subspace import load
tags=['dinov2B','visionfmB','jev']
def run(worker):
    ot.cache=P
    ot.sig+=Path(__file__).read_bytes()+Path('site_transfer/residual.py').read_bytes()+Path('site_transfer/models.py').read_bytes()
    t.set_num_threads(1)
    for k,tag in enumerate(tags):
        while t.cuda.mem_get_info()[0]<14*2**30:time.sleep(10)
        X,digest=ot.dataset(tag)
        for j,c in enumerate(b.centers):
            if (j+k)%2!=worker: continue
            tr,i,x,_,o,*rest=b.split(X,c,'outer')
            _,ix,prior=source_data(x.mean((1,2))[tr],b.groups[tr],b.y[tr])
            risk=shifts(o[tr].cpu().numpy().astype(float),b.y[tr],b.groups[tr])
            for m,change in [('Shrink',.5*prior[ix]),('Risk',risk)]:
                a=o.clone()
                a[tr]+=t.tensor(change,dtype=t.float32,device='cuda')
                assert t.equal(a[i],o[i])
                for s in seeds:
                    ot.fit(x,tr,i,a,f'confirm_{tag}_{c}_{s}_{m}',digest,s,6)
            del x,rest
        del X
        t.cuda.empty_cache()

def report():
    scores=[];test=[];detail=[]
    for tag in tags:
        d={}
        for m in ['R4','Shrink','Risk']:
            z=np.full((3,984),np.nan)
            octlog=z.copy()
            for j,s in enumerate(seeds):
                w,v,o=load('R4',s,tag)
                for c in b.centers:
                    i=np.flatnonzero(b.groups==c)
                    if m=='R4':
                        f=(o+(w*v).sum((1,2)))[i]
                    else:
                        with np.load(P/f'confirm_{tag}_{c}_{s}_{m}.npz') as data:
                            np.testing.assert_array_equal(data['ids'],i)
                            np.testing.assert_allclose(data['off'],o[i],atol=2e-6)
                            f=data['z']
                    z[j,i]=f
                    octlog[j,i]=f-o[i]
                    detail.append(dict(tag=tag,center=c,method=m,seed=s,**scalar(b.y[i],f)))
            assert np.isfinite(z).all()
            d[m]=dict(auc=auc(z),nll=avg(loss(z)),mid_sd=midpoint(octlog))
            scores.append(dict(tag=tag,method=m,**{k:v[0] for k,v in d[m].items()}))
            if m!='R4':
                for key,(p,u) in d[m].items():
                    q,v=d['R4'][key]
                    test.append(dict(tag=tag,method=m,ref='R4',metric=key,diff=p-q,**interval(u-v)))
    assert len(list(P.glob('confirm_*.npz')))==90
    pd.DataFrame(detail).to_csv(D/'backbone_detail.csv',index=False)
    pd.DataFrame(scores).to_csv(D/'backbones.csv',index=False)
    adjust(pd.DataFrame(test)).to_csv(D/'backbone_paired.csv',index=False)
    print(pd.DataFrame(scores))
if __name__=='__main__':
    if sys.argv[1]=='stats':report()
    else:run(int(sys.argv[1]))
