"""Same 20-image batch and prompt as stage 197. No labels consumed in model."""
import sys,os,hashlib,json,time
from pathlib import Path
import numpy as np
root=Path(os.environ['JEV_DATA_ROOT'])
sys.path.insert(0,str(root.parent/'scripts'))
from rime_frame_worker import FrameJEV
stage=root/'197_rime_jev_20261012'
lock=json.loads((stage/'INPUT_LOCK.json').read_text())
manifest=json.loads((stage/'private/FRAME_INPUTS.json').read_text())
keys=sorted(manifest)
cache=Path('private/bare')
cache.mkdir(exist_ok=True)
def frame(i,j):
    p=manifest[keys[i]]['oct_sites'][str(j//10+1)][j%10]
    return p.replace(os.environ['JEV_OLD_PREFIX'],os.environ['JEV_NEW_PREFIX'],1)
def main():
    assert len(keys)==984
    model=FrameJEV(lock['model_bundle'])
    ref=np.load(stage/'private/frame_hidden.npy',mmap_mode='r')
    for i,j in [(0,0),(1,77)]:
        h,_,_=model.extract(frame(i,j),True)
        np.testing.assert_allclose(h,ref[i,j//10,j%10],atol=1e-5,rtol=0)
    print('PASS adapted archive parity',flush=True)
    with model.model.disable_adapter():
        model.null=model.forward(model.gray_features)
        reverse='--reverse' in sys.argv
        for i in (reversed(range(984)) if reverse else range(984)):
            if reverse and (i==0 or (cache/f'{i-1}.npy').exists()):return
            file=cache/f'{i}.npy'
            if file.exists():
                x=np.load(file)
                assert x.shape==(120,5120) and np.isfinite(x).all()
                continue
            vectors=[]
            for j in range(120):
                h,_,_=model.extract(frame(i,j),i==j==0)
                vectors.append(h)
            tmp=cache/f'part_{os.getpid()}.npy'
            np.save(tmp,np.stack(vectors))
            if file.exists():
                np.testing.assert_array_equal(np.load(tmp),np.load(file))
                tmp.unlink()
            else:tmp.replace(file)
            print(i,time.ctime(),flush=True)
    if reverse:return
    x=np.lib.format.open_memmap('private/bare_tmp.npy',mode='w+',dtype='float32',shape=ref.shape)
    for i in range(984):x[i]=np.load(cache/f'{i}.npy').reshape(12,10,5120)
    x.flush()
    Path('private/bare_tmp.npy').replace('private/bare.npy')
if __name__=='__main__':main()
