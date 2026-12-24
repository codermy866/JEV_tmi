"""Independent source-only confirmation on a disjoint larger technical pool."""
from native_screen import *
import native_screen as sc
from functools import lru_cache
root=Path('private/confirm')
root.mkdir(exist_ok=True)
sc.d=root
sc.features=lru_cache(8)(sc.features)
old={i for p in split.values() for v in p for i in v}
r=np.random.default_rng(187)
for c in centers:
    pool=[r.permutation([i for i,v in enumerate(rows[:760]) if i not in old and v['center']==c and y(i)==k]) for k in [0,1]]
    k=min(len(pool[1])//2,max(4,8-len(pool[0])//2))
    counts=[8-k,k]
    assert all(0<n and 2*n<=len(a) for a,n in zip(pool,counts))
    split[c]=[np.concatenate([v[j*n:(j+1)*n] for v,n in zip(pool,counts)]) for j in (0,1)]
    assert not set(split[c][0])&set(split[c][1])
def run():
    net=InterventionJEV(p)
    gradients(net)
    for c in centers:
        f=root/f'{c}.npy'
        if not f.exists():
            np.save(root/'tmp.npy',validate(net,None,split[c][1]))
            (root/'tmp.npy').replace(f)
    plan=pd.read_csv('results/native/source_shortlist.csv')
    data=[]
    for outer in centers:
        src=[c for c in centers if c!=outer]
        tr=np.concatenate([split[c][0] for c in src])
        va=np.concatenate([split[c][1] for c in src])
        assert not set(tr)&set(va) and not old&set([*tr,*va])
        labels=np.array([y(i) for i in va]).reshape(4,8)
        for seed in [17,29,43]:
            def make(name):
                t.manual_seed(seed)
                return Slot(rank=8,mode='attention' if name=='V05' else 'moment').cuda()
            sc.model=make
            for m,trial in [('V04',0)]+list(plan.loc[plan.outer==outer,['method','trial']].itertuples(index=False,name=None)):
                f=root/f'{outer}_{seed}_{m}.npz'
                if not f.exists():
                    if m=='V04':
                        scores=np.concatenate([np.load(root/f'{c}.npy') for c in src])
                        norm=0
                    elif m=='V05' and seed!=17:
                        # No stochasticity in the zero-initialized linear attention step.
                        with np.load(root/f'{outer}_17_{m}.npz') as a:scores,norm=a['scores'],float(a['norm'])
                    else:
                        model,norm=update(m,tr,[.00012,.00048][int(trial)-1])
                        scores=validate(net,model,va)
                    np.savez(root/'tmp.npz',scores=scores,norm=norm)
                    (root/'tmp.npz').replace(f)
                with np.load(f) as a:
                    scores=a['scores'].reshape(4,8)
                    data.append(dict(outer=outer,seed=seed,method=m,gradient=float(a['norm']),source_auc=np.mean([roc_auc_score(v,q) for v,q in zip(labels,scores)]),source_nll=np.logaddexp(0,(1-2*labels)*scores).mean(),deterministic_reuse=(m in ['V04','V05'] and seed!=17)))
                print(outer,seed,m,flush=True)
    pd.DataFrame(data).to_csv('results/native/source_confirmation.csv',index=False)
if __name__=='__main__':run()
