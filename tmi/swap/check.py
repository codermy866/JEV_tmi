import numpy as np
rng=np.random.default_rng(892)
a=rng.normal(size=120);v=rng.normal(size=120);w=np.exp(a)/np.exp(a).sum();z=w@v;q=w*(v-z)
err=[]
for j in range(120):
 for i in range(j//10*10,j//10*10+10):
  x=np.arange(120);x[j]=i
  err.append(abs(w[x]@v[x]/w[x].sum()-z-(q[i]-q[j])/(1+w[i]-w[j])))
print(max(err))
assert max(err)<1e-12
