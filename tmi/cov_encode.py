"""Frozen tower, equal-size SDPA batches. Boxes are pixel edges xyxy."""
import hashlib,sys,time,types,io
from concurrent.futures import ThreadPoolExecutor
from PIL import Image,ImageOps
import torch as t
from transformers.models.qwen3_5.modeling_qwen3_5 import Qwen3_5VisionAttention,apply_rotary_pos_emb_vision
from phys_read import path,hashes,rows,np,Path
from phys_tokens import load
from cov_math import WIN
ROOT=Path('private/views');ROOT.mkdir(exist_ok=True)
def batch(self,hidden_states,cu_seqlens,rotary_pos_emb=None,position_embeddings=None,**kw):
 n=len(hidden_states)
 q,k,v=self.qkv(hidden_states).view(n,3,self.num_heads,-1).unbind(1)
 q,k=apply_rotary_pos_emb_vision(q,k,*position_embeddings)
 def reshape(x):return x.reshape(-1,36,self.num_heads,self.head_dim).transpose(1,2)
 o=t.nn.functional.scaled_dot_product_attention(*map(reshape,[q,k,v]),scale=self.scaling)
 return self.proj(o.transpose(1,2).reshape(n,-1))
def read(i):
 views=[];boxes=[];quality=[]
 for s in range(1,13):
  for raw in rows[i]['oct_sites'][str(s)]:
   p=path(raw);blob=p.read_bytes();assert hashlib.sha256(blob).hexdigest()==hashes[str(p)]
   im=Image.open(io.BytesIO(blob)).convert('RGB')
   w,h=im.size;assert w==1200
   def small(x):return x.resize((96,96),Image.Resampling.BILINEAR)
   b=[(a*100,0,c*100,h) for a,c in WIN]
   a=int(256*w/h);l=round((a-224)/2)
   crop=im.resize((a,256),Image.Resampling.BILINEAR).crop((l,16,l+224,240))
   full=small(im);pad=ImageOps.pad(im,(96,96),method=Image.Resampling.BILINEAR)
   side=np.asarray(full).copy();side[6:90,round(96*l/a):round(96*(l+224)/a)]=0
   bg=np.asarray(full).copy();bg[6:90,4:92]=0
   quality.append([(np.asarray(full).mean(-1)<10).mean(),(np.asarray(full).mean(-1)>240).mean(),bg.mean()])
   views.append(np.stack([small(im.crop(r)) for r in b]+[small(crop),full,pad,side,bg]))
   boxes.append(b+[(l*w/a,h/16,(l+224)*w/a,15*h/16)]+[(0,0,w,h)]*4)
 return np.stack(views),np.array(boxes),np.array(quality)
def patches(x):
 return ((x.float()/255-.5)*2).reshape(-1,3,2,16,3,2,16,3).permute(0,1,4,2,5,7,3,6).reshape(-1,3,1,16,16).expand(-1,-1,2,-1,-1).reshape(-1,1536)
@t.inference_mode()
def main():
 t.cuda.set_per_process_memory_fraction(.34)
 cfg=hashlib.sha256(Path(__file__).read_bytes()+Path('cov_math.py').read_bytes()).hexdigest()
 net=load();proj=t.randn(5120,128,generator=t.Generator().manual_seed(326)).cuda()/128**.5
 def encode(x):return net(patches(x),grid_thw=t.tensor([[1,6,6]]*len(x),device='cuda')).pooler_output
 ids=[]
 for i in range(*map(int,sys.argv[1:])):
  f=ROOT/f'{i}.npz'
  if f.exists():
   with np.load(f) as d:assert str(d['cfg'])==cfg
  else:ids.append(i)
 with ThreadPoolExecutor(4) as pool:
  todo={}
  for j,i in enumerate(ids):
   for k in ids[j:j+6]:
    if k not in todo:todo[k]=pool.submit(read,k)
   x,box,quality=todo.pop(i).result();x=t.tensor(x.reshape(-1,96,96,3),device='cuda')
   if not j:
    ref=encode(x[:4])
    for m in net.modules():
     if isinstance(m,Qwen3_5VisionAttention):m.forward=types.MethodType(batch,m)
    check=encode(x[:4]);print('attention difference',float((ref-check).abs().max()))
    t.testing.assert_close(ref,check,atol=.02,rtol=.02)
   out=t.cat([(encode(v).float()@proj).half() for v in x.split(120)]).view(120,10,9,128).cpu().numpy()
   assert np.isfinite(out).all()
   tmp=ROOT/f'tmp{i}.npz';np.savez(tmp,x=out,box=box,quality=quality,cfg=cfg);tmp.replace(ROOT/f'{i}.npz')
   print(i,time.ctime(),t.cuda.max_memory_allocated()/1e9,flush=True)
if __name__=='__main__':main()
