"""Frozen torchvision backbones. A uses archived crops, B uses each weights preset."""
import json,os,sys,hashlib,time
from pathlib import Path
from concurrent.futures import ThreadPoolExecutor
import torch as t
import torchvision.models as models
import numpy as np
from PIL import Image
root=Path(os.environ['JEV_DATA_ROOT'])
manifest=json.loads((root/'197_rime_jev_20261012/INPUT_LOCK.json').read_text())
rows=sorted(json.loads(Path(manifest['cohort_path']).read_text()),key=lambda r:r['key'])
pixels=Path(os.environ['JEV_PHYSICAL_CACHE']).parent/'pixels'
weights=dict(resnet50=models.ResNet50_Weights.IMAGENET1K_V2,convnext_tiny=models.ConvNeXt_Tiny_Weights.IMAGENET1K_V1,vit_b_16=models.ViT_B_16_Weights.IMAGENET1K_V1)
def raw(path):
    with Image.open(path.replace(os.environ['JEV_OLD_PREFIX'],os.environ['JEV_NEW_PREFIX'],1)) as im:
        return preset(im.convert('RGB'))
def data(i):
    if mode=='A':
        x=t.from_numpy(np.load(pixels/f'{i}.npz')['x']).permute(0,3,1,2).float()/255
        return (x-t.tensor(preset.mean)[None,:,None,None])/t.tensor(preset.std)[None,:,None,None]
    files=[p for j in range(1,13) for p in rows[i]['oct_sites'][str(j)]]
    return t.stack(list(pool.map(raw,files)))
@t.inference_mode()
def run(name,mode):
    tag=name+mode
    w=weights[name]
    p=Path('private/weights')/w.url.split('/')[-1]
    sha=hashlib.sha256(p.read_bytes()).hexdigest()
    assert sha.startswith(p.stem.split('-')[-1] if name!='dinov2' else '0b8b82f85de91b424aded121c7e1dcc2b7bc6d0adeea651bf73a13307fad8c73')
    net=getattr(models,name)(weights=None)
    net.load_state_dict(t.load(p,map_location='cpu',weights_only=True))
    if name=='resnet50':net.fc=t.nn.Identity()
    elif name=='convnext_tiny':net.classifier[-1]=t.nn.Identity()
    elif name=='vit_b_16':net.heads=t.nn.Identity()
    net.eval().cuda()
    dst=Path('private')/tag
    dst.mkdir(exist_ok=True)
    cfg=dict(sha=sha,preprocess=str(preset) if mode=='B' else 'ResizeShortest256CenterCrop224 ImageNet normalization',input=manifest['frame_manifest_sha256'],params=sum(x.numel() for x in net.parameters()),layer='preclassifier',torch=t.__version__)
    meta=dst/'manifest.json'
    if meta.exists():assert json.loads(meta.read_text())==cfg
    else:meta.write_text(json.dumps(cfg))
    with ThreadPoolExecutor(1) as prefetch:
        todo=[i for i in range(984) if not (dst/f'{i}.npz').exists()]
        if todo:f=prefetch.submit(data,todo[0])
        for j,i in enumerate(todo):
            start=time.time()
            x=f.result()
            if j+1<len(todo):f=prefetch.submit(data,todo[j+1])
            t.cuda.synchronize()
            tick=time.time()
            h=net(x.cuda()).cpu().numpy()
            assert len(h)==120 and np.isfinite(h).all()
            np.savez(dst/'tmp.npz',h=h,seconds=time.time()-tick,elapsed=time.time()-start,mem=t.cuda.max_memory_allocated()/2**20)
            (dst/'tmp.npz').replace(dst/f'{i}.npz')
            if i%20==0:print(tag,i,h.shape,time.time()-start,flush=True)
    a=np.stack([np.load(dst/f'{i}.npz')['h'] for i in range(984)])
    np.save(dst.with_suffix('.npy'),a.reshape(984,12,10,-1))
if __name__=='__main__':
    name,mode=sys.argv[1:]
    preset=weights[name].transforms()
    with ThreadPoolExecutor(6) as pool:run(name,mode)
