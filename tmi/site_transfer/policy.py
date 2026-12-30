"""Thresholds from empirical source-only positive score distributions."""
import numpy as np
from .select import source,b,seeds
from sampling_stats import W
from functools import lru_cache

def groups(m,c,s):
    ix,f,_=source(m,c,s)
    return [(h,f[(b.groups[ix]==h)&(b.y[ix]==1)],f[(b.groups[ix]==h)&(b.y[ix]==0)]) for h in b.centers if h!=c]

def simple(blocks,rho):
    values=np.sort(np.concatenate([p for h,p,n in blocks]))
    F=np.stack([np.searchsorted(np.sort(p),values,'right')/len(p) for h,p,n in blocks])
    worst=(1-rho)*F.mean(0)+rho*F.max(0)
    return values[np.argmax(worst>.1+1e-12)]

@lru_cache(None)
def choose_rho(m,c):
    perf=[]
    levels=np.linspace(0,1,5)
    for s in seeds:
        a=groups(m,c,s)
        perf.append([np.mean([(n<simple(a,r)).mean() for h,p,n in a]) for r in levels])
    sp=np.mean(perf,axis=0)
    return levels[np.flatnonzero(sp>=sp[0]-.02-1e-12)[-1]]

def calculate(m,c,s,all_policies):
    # Include the original cohort as draw zero. The other rows use paired stratified draws.
    a=groups(m,c,s)
    rho=choose_rho(m,c) if all_policies else 0.
    ps=np.concatenate([p for h,p,n in a])
    ix=np.argsort(ps)
    v=ps[ix]
    ws=[]
    for h,p,n in a:
        k=b.y[b.groups==h]==1
        ws.append(np.vstack((np.ones(len(p)),W[h][:,k])).astype('int16'))
    counts=np.column_stack(ws)[:,ix]
    pooled=v[np.argmax(counts.cumsum(1,dtype=np.int16)>len(ps)//10,axis=1)]
    cuts={'Pool':pooled}
    if all_policies:
        nh=np.array([len(p) for _,p,_ in a])
        ordinal=np.repeat(np.arange(len(a)),nh)[ix]
        F=np.zeros(counts.shape)
        worst=np.zeros_like(F)
        for j,n in enumerate(nh):
            p=(counts*(ordinal==j)).cumsum(1,dtype=np.int16)/n
            F+=p/len(a)
            np.maximum(worst,p,out=worst)
        for name,x in [('Equal',0),('Worst',1),('HalfRisk',.5),('Budget',rho)]:
            cuts[name]=v[np.argmax(((1-x)*F+x*worst)>.10+1e-12,axis=1)]
            assert cuts[name][0]==simple(a,x)
        assert (cuts['Equal']>=cuts['HalfRisk']).all() and (cuts['HalfRisk']>=cuts['Worst']).all()
    return cuts,rho

def test():
    for c in b.centers:
        for s in seeds:
            a=groups('R4',c,s)
            cuts,_=calculate('R4',c,s,True)
            p=np.sort(np.concatenate([p for h,p,n in a]))
            assert cuts['Pool'][0]==p[len(p)//10]
            assert cuts['Worst'][0]==min(np.sort(p)[len(p)//10] for h,p,n in a)
            for key,x in [('Equal',0),('HalfRisk',.5),('Worst',1)]:
                f=np.array([(p<cuts[key][0]).mean() for h,p,n in a])
                assert (1-x)*f.mean()+x*f.max()<=.10+1e-12
    print('Threshold rules and exact endpoint checks passed')
if __name__=='__main__':test()
