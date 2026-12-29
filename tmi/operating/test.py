"""Numerical validation on analytical test cases, excluded from every results table."""
from .projection import test
from .eval import np,threshold,maxima
from .decompose import lower,split
from itertools import combinations
from sklearn.metrics import roc_auc_score
def verify():
    test()
    seq=np.arange(127)
    assert threshold(seq,np.ones(127),.9)==12
    rng=np.random.default_rng(727)
    pos=seq%2==0
    a=rng.normal(size=len(seq))
    assert np.isclose(lower(a,pos,np.ones((1,len(seq))),1)[0],roc_auc_score(pos,a))
    info=split(a,a+.3,pos)
    assert abs(info['se_residual'])<1e-12 and abs(info['sp_residual'])<1e-12
    # More than 63,000 possible masks on two blocks.
    u=rng.normal(size=(3,2,10))
    combos=np.array(list(combinations(range(10),5)))
    window=np.arange(6)[:,None]+np.arange(5)
    gap=np.array([np.setdiff1d(np.arange(10),r) for r in window])
    parity=np.arange(10).reshape(5,2).T
    for name,idx in [('random',combos),('window',window),('gap',gap),('shift',parity)]:
        vals=u[:,:,idx].sum(-1)
        brute=(vals[:,0,:,None]+vals[:,1,None,:]).max((1,2))
        np.testing.assert_allclose(maxima(u)[name],brute)
    print('Exact mask, threshold, decomposition and ROC checks passed')
if __name__=='__main__':verify()
