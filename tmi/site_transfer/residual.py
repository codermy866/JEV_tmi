from .train import b,t,np,P,D,sys,os,folds,seeds,fit,hashlib,Path,time
from scipy.special import expit
extra=['Risk','Mix','Placebo']
def residual(offset,y):
    # Vector d_i solves the ridge intercept score after removing term i.
    lo,hi=np.full(len(y),-32.),np.full(len(y),32.)
    def score(v):
        return (expit(offset[None,:]+v[:,None])-y).sum(1)-(expit(offset+v)-y)+v
    for _ in range(42):
        d=(lo+hi)/2
        lower=score(d)<0
        lo=np.where(lower,d,lo)
        hi=np.where(lower,hi,d)
    d=(lo+hi)/2
    assert abs(score(d)).max()<1e-7
    return d
def shifts(off,y,h):
    whole=residual(off,y)
    out=np.empty_like(whole)
    for c in np.unique(h):
        i=h==c
        out[i]=residual(off[i],y[i])-whole[i]
    return out
def run(worker,stage):
    t.set_num_threads(1)
    if stage=='outer':assert (D/'risk_locked.csv').exists()
    while t.cuda.mem_get_info()[0]<14*2**30:time.sleep(10)
    code=b''.join(Path(f).read_bytes() for f in [__file__,'site_transfer/train.py','site_transfer/models.py',
              'structured_base.py','jev_interval.py','study.py','private/logs/hash'])+b.y.tobytes()
    X=t.tensor(np.load('private/projectedA.npy'),device='cuda',dtype=t.float32)
    y=t.tensor(b.y,dtype=t.float32,device='cuda')
    for j,(c,h) in enumerate(folds()):
        if j%2!=worker or (stage=='outer')!=(h=='outer'):continue
        tr,val,x,_,off,*rest=b.split(X,c,h)
        assert np.array_equal(tr,np.flatnonzero((b.groups!=c)&(b.groups!=h)))
        delta=shifts(off[tr].cpu().numpy().astype(float),b.y[tr],b.groups[tr])
        for m in extra:
            change={'Risk':delta,'Mix':delta*.5,'Placebo':np.random.default_rng(7001).permutation(delta)}[m]
            offsets=off.clone()
            offsets[tr]+=t.tensor(change,dtype=t.float32,device='cuda')
            assert t.equal(offsets[val],off[val])
            for s in seeds:fit(x,offsets,y,tr,val,c,h,s,m,(None,None,None),code)
        del x,rest
if __name__=='__main__':run(int(sys.argv[1]),sys.argv[2])
