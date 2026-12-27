from .conditional_train import *
from functools import lru_cache
grid=[13,14,15,16,17,20,21,23,24,26,27,28,38,39]
extra=[31,32,33,34,35,36,37,38,39,48,54,55,56,57,58,59,60,61,62,63,64,65,66,67,68,69,70,71,72,73,74,75,76,77]
models=[10,*range(13,31),*extra]
def register():
 import subprocess
 base=json.loads((out/'preregistered_protocol.yaml').read_text())
 cfg=dict(base_git=subprocess.check_output(['git','rev-parse','HEAD'],text=True).strip(),code={f.name:hashlib.sha256(f.read_bytes()).hexdigest() for f in Path('observation_sufficiency').glob('*.py')},split=base['patient_split_hash'],data='stage200 FR1 + frozen features, 984 subjects',seed=seeds,lr=.00012,weight_decay=.02,epochs=20,batch=64,optimizer='AdamW',grid=grid,models=models,history=hist,threshold=0,strict_coc=.1,selection='Full 20 epochs seed 17. Top 8 then 3 by eligibility and score on four source folds. Confirm 3 plus anchors on 29 and 43. M50 best confirmed research (if none eligible diagnostic only); M51 deployment includes M05 fallback. Cross only if eligible new beats 05 in source score in >=3 folds.',guard='delta AUC>=-.005 NLL<=.005 stableFN<=.01 correction>=-.01',score='delta AUC minus .025 relative harm change',primary=['auc','harm'],protection=['nll','stableFN','correction','coc'],secondary='AP Brier ECE calibration CA3/5/8 stability geometry budget cost',tests='10000 paired within center and class, mean seeds and centers. Holm primary 50/51 vs 5,6,7,3,10,48,45; protection separate; cross separate',NI=[.005,.01,.02],stop='no outer retuning. A significant AUC and guards plus mechanism; B NI and significant >=15% reduction with guards versus simple controls; C requires independent analysis and replication',range_note='finite one-factor controls in conditional_train, gradient targets .025/.05/.10/.20, eps 0/.001/.005/.01')
 with plan.open('x') as f:json.dump(cfg,f,indent=2)
@lru_cache(None)
def samples(n):
 g=t.Generator(device='cuda').manual_seed(1832)
 return t.rand((128,n,12,10),device='cuda',generator=g).topk(5).indices
def score(d):
 i=d['ids'];y=Y[i];z=d['z'];h=d['off']
 w,v,o,sg=[t.tensor(a,dtype=t.double,device='cuda') for a in [d['w'],d['v'],h,2*y-1]]
 ix=samples(len(i));a=w.expand(128,-1,-1,-1).gather(3,ix)
 sub=(a*v.expand(128,-1,-1,-1).gather(3,ix)).sum((2,3))/a.sum((2,3))
 r=(w*v).sum((1,2));harm=(softplus(-sg*(sub+o))-softplus(-sg*(r+o))).relu().mean().item()
 wrong=(h>=0)!=y
 fn=certify(w,-v-o[:,None,None])[0][:,4].cpu().numpy()
 return dict(auc=roc_auc_score(y,z),nll=np.logaddexp(0,z*(1-2*y)).mean(),octloss=np.logaddexp(0,(z-h)*(1-2*y)).mean(),harm=harm,stableFN=fn[y==1].mean(),correction=((z>=0)==y)[wrong].mean())
def rank(df):
 g=df.groupby('m').mean(numeric_only=True)
 a=g.loc[5]
 g['ok']=(g.auc>=a.auc-.005)&(g.nll<=a.nll+.005)&(g.stableFN<=a.stableFN+.01)&(g.correction>=a.correction-.01)
 g['score']=g.auc-a.auc-.025*(g.harm/a.harm-1)
 return g.sort_values(['ok','score'],ascending=False)
def select(X,c):
 act=[5,6,7]+grid;rows=[]
 for s in seeds:
  for h in b.centers:
   if h==c:continue
   tr,te,x,_,o,*_=b.split(X,c,h)
   teach=teacher(X,tr,c,h,'all','projectedA') if set(act)&{15,21,23,27,28} else None
   for m in act:
    d=old_inner(c,h,s) if m==5 else fit(x,tr,te,o,f'in_{c}_{h}_{s}_{m}',s,m,teach)
    rows.append(dict(outer=c,held=h,seed=s,m=m,**score(d)))
   del x
  df=pd.DataFrame(rows);g=rank(df[df.m.isin(act)])
  new=g.drop([5,6,7])
  if s==17:short=list(new.index[:8]);act=[5,6,7]+short[:3]
 df.to_csv(dest/f'inner_{c}.csv',index=False)
 rec=dict(research=int(new.index[0]),deployment=int(g.index[0]),eligible=bool(new.ok.iloc[0]),gain=float(new.score.iloc[0]),short=short)
 (root/f'lock_{c}.json').write_text(json.dumps(rec))
 print('LOCK',c,rec,flush=True)
def locked(c):return json.loads((root/f'lock_{c}.json').read_text())
def gate():return sum(locked(c)['eligible'] and locked(c)['gain']>0 for c in b.centers)>=3
def outer(X,c,tag):
 m=locked(c)['research'];primary=tag=='projectedA'
 for mode in (['all','oct'] if primary else ['all']):
  tr,te,x,_,o,*_=b.split(X,c,'outer')
  if mode=='oct':o=t.zeros_like(o)
  active=models if primary and mode=='all' else [10,*range(13,31),48] if primary else list(dict.fromkeys([13,21,28,m]))
  teach=teacher(X,tr,c,'outer',mode,tag)
  for k in active:
   if k==35:continue # exact identity; evaluate via the verified anchor
   for s in seeds:fit(x,tr,te,o,f'{tag}_{mode}_{c}_{s}_{k}',s,k,teach)
  del x
def run(device,stage,tag):
 if stage=='register':register();return
 if stage=='gate':sys.exit(not gate())
 X,sha=dataset(tag)
 assert X.shape[:3]==(984,12,10) and int(Y.sum())==303
 for c in b.centers[device::2] if tag=='projectedA' else b.centers:
  if stage=='inner':select(X,c)
  else:outer(X,c,tag)
if __name__=='__main__':run(int(sys.argv[1]),sys.argv[2],sys.argv[3] if len(sys.argv)>3 else 'projectedA')
