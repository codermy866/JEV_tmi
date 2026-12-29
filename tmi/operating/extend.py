from .train import b,t,np,folds,seeds,fit,Path,time,sys
from .projection import arms,construct,apply
import json
def run(worker):
    t.set_num_threads(1)
    files=['operating/train.py','operating/projection.py','operating/extend.py','operating/objectives.py','structured_base.py',
           'study.py','jev_interval.py','private/logs/hash']
    signature=b''.join(Path(f).read_bytes() for f in files)+b.y.tobytes()
    while t.cuda.mem_get_info()[0]<16*2**30:time.sleep(15)
    X=t.tensor(np.load('private/projectedA.npy'),device='cuda',dtype=t.float32)
    y=t.tensor(b.y,dtype=t.float32,device='cuda')
    for j,(c,h) in enumerate(folds()):
        if j%2!=worker:continue
        tr,te,x,edge,o,*rest=b.split(X,c,h)
        assert np.array_equal(tr,np.flatnonzero((b.groups!=c)&(b.groups!=h)))
        assert np.array_equal(te,np.flatnonzero(b.groups==(c if h=='outer' else h)))
        mu=x.mean((1,2))[tr].double()
        for m in arms:
            p=construct(mu,b.y[tr],b.groups[tr],m)
            params=[v.float() for v in p[:3]]+[p[3]]
            if m=='Frame':
                xx=t.empty_like(x)
                for i in range(0,len(x),80):xx[i:i+80]=apply(x[i:i+80],params,True)
            else:xx=apply(x,params)
            dif=float((x[te[:10]].diff(dim=2)-xx[te[:10]].diff(dim=2)).abs().max())
            if m!='Frame':assert dif<1e-5
            Path(f'private/runs/{c}_{h}_{m}.json').write_text(json.dumps(dict(**p[3],difference=dif)))
            for s in seeds: fit(c,h,s,m,tr,te,xx,edge,o,y,.1,signature)
            del xx
        del x,rest,edge
if __name__=='__main__':run(int(sys.argv[1]))
