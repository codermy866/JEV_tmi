"""Extra backbones. Never write historical OSL caches."""
from observation_sufficiency import train as ot
from .projection import construct,apply
from .train import b,sys,t,np,time,hashlib,Path,folds,seeds
from jacobian_subspace.subspace import load
backbones=['dinov2B','visionfmB','jev']
methods={'R0':2,'R4':6,'Oblique':6}
root=Path('private/cross')
def item(tag,c,h,s,m):
    return f'{tag}_{c}_{h}_{s}_{m}'
def run(worker):
    t.set_num_threads(1)
    ot.cache=root
    ot.sig+=Path(__file__).read_bytes()+Path('operating/projection.py').read_bytes()
    for tag in backbones:
        while t.cuda.mem_get_info()[0]<16*2**30:time.sleep(15)
        X,digest=ot.dataset(tag)
        assert X.shape[:3]==(984,12,10) and X.isfinite().all()
        for j,(c,h) in enumerate(folds()):
            if j%2!=worker:continue
            tr,te,x,edge,off,*rest=b.split(X,c,h)
            assert np.array_equal(te,np.flatnonzero(b.groups==(h if h!='outer' else c)))
            params=construct(x.mean((1,2))[tr].double(),b.y[tr],b.groups[tr],'Oblique')
            xx=apply(x,[q.float() for q in params[:3]]+[params[3]])
            for m,k in methods.items():
                for s in seeds:
                    name=item(tag,c,h,s,m)
                    ot.fit(xx if m=='Oblique' else x,tr,te,off,name,digest,s,k)
                    if h=='outer' and m!='Oblique':
                        w,v,o=load(m,s,tag)
                        with np.load(root/f'{name}.npz') as d:
                            np.testing.assert_allclose(d['z'],(o+(w*v).sum((1,2)))[te],atol=1e-4)
            del xx,x,edge,rest
        del X
        t.cuda.empty_cache()
if __name__=='__main__':run(int(sys.argv[1]))
