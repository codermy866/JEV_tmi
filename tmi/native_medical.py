"""Medical frozen controls, no fundus/SLO input."""
import torch as t, numpy as np
from pathlib import Path
from PIL import Image
import sys,time,os,json,hashlib,types
from concurrent.futures import ThreadPoolExecutor
from native_backbones import rows,pixels,manifest
from safetensors.torch import load_file
name,mode=sys.argv[1:]
tag=name+mode
dst=Path('private')/tag
dst.mkdir(exist_ok=True)
if name=='mirage':
    sys.path.insert(0,'private/MIRAGE/hf')
    from mirage_hf import MIRAGEWrapper
    net=MIRAGEWrapper()
    path=Path('private/weights/mirage.safetensors')
    net.model.load_state_dict({k.removeprefix('model.'):v for k,v in load_file(str(path)).items()})
    def encode(x):return net({'bscan':x}).mean(1)
    size=512
else:
    sys.path.insert(0,'private/VisionFM/models')
    # Only initialization depends on the third-party metric utilities.
    u=types.ModuleType('utils')
    u.trunc_normal_=t.nn.init.trunc_normal_
    sys.modules['utils']=u
    from vision_transformer import vit_base
    net=vit_base(img_size=[224],patch_size=16,num_classes=0,use_mean_pooling=False)
    path=Path('private/weights/visionfm.pth')
    assert path.stat().st_size==1507468320
    import argparse
    with t.serialization.safe_globals([argparse.Namespace,(np._core.multiarray.scalar,'numpy.core.multiarray.scalar'),np.dtype,type(np.dtype('float64')),type(np.dtype('float32')),type(np.dtype('int64'))]):
        d=t.load(path,map_location='cpu',weights_only=True,mmap=True)
    state={k.replace('module.','').replace('backbone.',''):v for k,v in d.get('teacher',d).items()}
    net.load_state_dict({k:state[k] for k in net.state_dict()})
    def encode(x):return t.cat([z[:,0] for z in net.get_intermediate_layers(x,4)],1)
    size=224
def frame(f):
    with Image.open(f.replace(os.environ['JEV_OLD_PREFIX'],os.environ['JEV_NEW_PREFIX'],1)) as im:
        return np.array(im.convert('RGB').resize((size,size),Image.Resampling.BILINEAR))
def sample(i):
    if mode=='A':a=np.load(pixels/f'{i}.npz')['x']
    else:
        paths=[f for j in range(1,13) for f in rows[i]['oct_sites'][str(j)]]
        a=np.stack(list(pool.map(frame,paths)))
    if name=='mirage':return t.tensor(np.stack([np.array(Image.fromarray(z).convert('L')) for z in a]))[:,None].float()/255
    return ((t.tensor(a).float()/255-t.tensor([.21091926,.21091926,.21091919]))/t.tensor([.17598894,.17598891,.17598893])).permute(0,3,1,2)
@t.inference_mode()
def run():
    cfg=dict(sha=hashlib.sha256(path.read_bytes()).hexdigest(),input=manifest['frame_manifest_sha256'],preprocess=tag,params=sum(v.numel() for v in net.parameters()))
    m=dst/'manifest.json'
    if m.exists():assert json.loads(m.read_text())==cfg
    else:m.write_text(json.dumps(cfg))
    net.eval().cuda()
    for i in range(984):
        if (dst/f'{i}.npz').exists():continue
        start=time.time()
        x=sample(i)
        tick=time.time()
        a=t.cat([encode(z.cuda()).cpu() for z in x.split(40)]).numpy()
        assert a.ndim==2 and len(a)==120 and np.isfinite(a).all()
        np.savez(dst/'tmp.npz',h=a,seconds=time.time()-tick,elapsed=time.time()-start,mem=t.cuda.max_memory_allocated()/2**20)
        (dst/'tmp.npz').replace(dst/f'{i}.npz')
        if i%20==0:print(tag,i,a.shape,time.time()-start,flush=True)
    a=np.stack([np.load(dst/f'{i}.npz')['h'] for i in range(984)])
    np.save(dst.with_suffix('.npy'),a.reshape(984,12,10,-1))
with ThreadPoolExecutor(6) as pool:run()
