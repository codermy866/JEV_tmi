"""Reference QG-MIL light preset with the same clinical offset, folds and optimizer."""
import subprocess
from .train import b,t,np,P,D,sys,os,time,folds,seeds,F,path,hashlib,Path
from private.qg.qgmil import get_qgmil_model
pin='5f4dbe93b65b949da69ecaf49a7a569878ace5eb'
def run(worker,stage):
    t.set_num_threads(1)
    assert subprocess.check_output(['git','-C','private/qg','rev-parse','HEAD']).decode().strip()==pin
    subprocess.run(['git','-C','private/qg','diff','--exit-code','HEAD'],check=True)
    if stage=='outer':assert (D/'locked.csv').is_file()
    while t.cuda.mem_get_info()[0]<14*2**30:time.sleep(10)
    X=t.tensor(np.load('private/projectedA.npy'),device='cuda',dtype=t.float32)
    y=t.tensor(b.y,dtype=t.float32,device='cuda')
    for j,(c,h) in enumerate(folds()):
        if (h=='outer')!=(stage=='outer') or j%2!=worker:continue
        tr,val,x,_,off,*rest=b.split(X,c,h)
        assert np.array_equal(val,np.flatnonzero(b.groups==(c if h=='outer' else h)))
        x=x.flatten(1,2)
        for s in seeds:
            dest=path('QG',c,h,s)
            version=hashlib.sha256(Path(__file__).read_bytes()+tr.tobytes()+val.tobytes()+dest.name.encode()
                                  +off[tr].cpu().numpy().tobytes()+Path('private/logs/hash').read_bytes()+b.y.tobytes()).hexdigest()
            if dest.exists():
                with np.load(dest) as a:assert str(a['version'])==version and np.array_equal(a['ids'],val)
                continue
            rng=np.random.default_rng(s)
            t.manual_seed(s)
            net=get_qgmil_model('qgmil_light',in_dim=5120,embed_dim=256,hidden_size=256,num_classes=1).cuda()
            opt=t.optim.AdamW(net.parameters(),lr=.00012,weight_decay=.02,fused=True)
            log=[]
            t.cuda.synchronize()
            t.cuda.reset_peak_memory_stats()
            start=time.time()
            for e in range(20):
                order=rng.permutation(tr)
                for k in range(0,len(tr),64):
                    i=order[k:k+64]
                    z=net(x[i])['logits'].flatten()+off[i]
                    loss=F.binary_cross_entropy_with_logits(z,y[i])
                    opt.zero_grad(set_to_none=True)
                    loss.backward()
                    opt.step()
                    log.append(loss.detach())
            net.eval()
            with t.no_grad():
                pred=t.cat([net(x[i])['logits'].flatten()+off[i] for i in np.array_split(val,8)]).cpu().numpy()
            log=t.stack(log).cpu().numpy()
            assert np.isfinite(pred).all() and np.isfinite(log).all()
            dt=time.time()-start
            tmp=dest.with_suffix('.tmp.npz')
            np.savez(tmp,version=version,ids=val,f=pred,off=off[val].cpu().numpy(),log=log,
                     elapsed=dt,gpu=os.environ['CUDA_VISIBLE_DEVICES'],peak=t.cuda.max_memory_allocated()/2**20,
                     parameters=sum(a.numel() for a in net.parameters()))
            tmp.replace(dest)
            print(time.strftime('%T'),dest.stem,round(dt,2),flush=True)
        del x,rest
if __name__=='__main__':run(int(sys.argv[1]),sys.argv[2])
