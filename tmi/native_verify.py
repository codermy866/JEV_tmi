"""Check independent mapping, frozen cache packing, paired OOF reconstruction."""
from native_stats import *
from study import keys,rows
from hashlib import sha256
import json,torch as t
from PIL import Image
import os
def source():
    assert len(set(keys))==984 and sum(b.y)==303
    folder=b.BASE
    meta=json.loads((folder.parent/'FEATURE_MANIFEST.json').read_text())
    ix=json.loads((folder/'PACKED_FRAME_INDEX.json').read_text())
    f=json.loads((folder/'FRAME_INPUTS.json').read_text())
    hashes=json.loads((folder/'FRAME_IMAGE_HASHES.json').read_text())
    src=Path(os.environ['JEV_PHYSICAL_CACHE']).parent/'pixels'
    a=np.load('private/projectedA.npy',mmap_mode='r')
    u=np.load('private/towerA.npy',mmap_mode='r')
    for k,name in [('packed','frame_hidden.npy'),('index','PACKED_FRAME_INDEX.json')]:
        with (folder/name).open('rb') as h:
            m=sha256()
            for chunk in iter(lambda:h.read(2**22),b''):m.update(chunk)
        assert m.hexdigest()==meta[k+'_sha256']
    for i,key in enumerate(keys):
        assert f[key]['center']==b.groups[i] and f[key]['oct_sites']==rows[i]['oct_sites']
        for j in range(120):
            r=ix[i*120+j]
            assert (r['patient'],r['site'],r['frame'])==(i,j//10,j%10)
        if i%41==0 or i==983:
            q=t.load(f'private/qwen_bf16_224/{i}.pt',map_location='cpu',weights_only=True)
            np.testing.assert_array_equal(q['slot'].float().mean(1).numpy(),a[i].reshape(120,-1))
            np.testing.assert_array_equal(q['tower'].numpy(),u[i].reshape(120,-1))
            x=np.load(src/f'{i}.npz')['x']
            for j in (0,45,119):
                path=Path(rows[i]['oct_sites'][str(j//10+1)][j%10].replace(os.environ['JEV_OLD_PREFIX'],os.environ['JEV_NEW_PREFIX'],1))
                assert sha256(path.read_bytes()).hexdigest()==hashes[str(path)]
                with Image.open(path) as im:
                    w,h=im.size
                    im=im.convert('RGB').resize((int(256*w/h),256) if w>=h else (256,int(256*h/w)),Image.Resampling.BILINEAR)
                    l=round((im.width-224)/2);v=round((im.height-224)/2)
                    np.testing.assert_array_equal(x[j],np.array(im.crop((l,v,l+224,v+224))))
    print('PASS index/identity, packed hashes, 25 cache probes, 75 raw crops')
def contrasts():
    pred={}
    for tag in ['jev','towerA','projectedA','resnet50A','convnext_tinyA','vit_b_16A']:
        for m in ['fullvar','exact','uniform_reg']:
            name=tag+'_all_'+m
            pred[name]=read(tag+'_all',m)[0]
    c,h,d=evaluate(pred)
    pairs=[(k,'jev_all_'+k.split('_all_')[1]) for k in pred if not k.startswith('jev_')]
    paired(pairs,h,d).to_csv(out/'exploratory_layer_pairs.csv',index=False)
    for c in b.centers:
        tr,te,*_=b.inputs(c,'outer')
        assert not set(tr)&set(te)
        for j,seed in enumerate(s.SEEDS):
            for m in ('fullvar','exact'):
                file=Path('../../site_1222/tmi/private/site_budget_v1')/f'{c}_outer_{seed}_{m}.npz'
                with np.load(file) as z:
                    np.testing.assert_array_equal(z['ids'],te)
                    np.testing.assert_allclose(pred['jev_all_'+m][j,te],z['scores'][0]+z['b'],atol=1e-5)
    print('PASS archived logits')
if __name__=='__main__':
    contrasts()
    source()
