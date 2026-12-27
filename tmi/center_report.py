from pathlib import Path
import pandas as pd,numpy as np,matplotlib as mpl
mpl.use('Agg')
import matplotlib.pyplot as plt
p=Path('results/centering')
def table(n):return pd.read_csv(p/(n+'.csv'))
m=table('manifest')
assert len(m)==360 and len(m.drop_duplicates(['family','mode','center','seed','arm']))==360
assert m.max_replay_error.count()==120 and m.max_replay_error.max()<1e-4
assert m.groupby(['family','mode','seed','arm']).n.sum().eq(984).all()
for n,size in [('summary',48),('sampling',240),('paired',160),('centers',240),('matched_tests',44),('mechanism',80)]:
 a=table(n)
 assert len(a)==size and np.isfinite(a.select_dtypes('number').values).all(),(n,len(a))
d=table('paired')
s=table('summary')
g=table('sampling')
m=table('mechanism')
a=table('invariance')
assert a.logit_error.max()<1e-10 and a[a.arm=='exact'].max_penalty_change.max()<1e-10
pd.read_csv('private/logs/devices.csv').to_csv(p/'gpu.csv',index=False)
mpl.rcParams.update({'font.size':9,'svg.fonttype':'none','axes.spines.top':False,'axes.spines.right':False,'axes.grid':True,'grid.alpha':.2})
fig,axes=plt.subplots(1,3,figsize=(11,3.8))
for fam,label,color in [('V','Within-site variance','#006d77'),('A','Adjacent difference','#c75228')]:
 keys=['zero','half','exact','over','stop','mean']
 for ax,frame,col,ylabel in zip(axes,[s,s,g[g.protocol=='random5']],['auc','nll','mse'],['AUROC','Negative log likelihood','Five-frame logit MSE']):
  z=frame[(frame['mode']=='all')&(frame.matched==0)&(frame.family==fam)].set_index('arm').loc[keys,col]
  ax.scatter(range(6),z,color=color,label=label)
  ax.set_xticks(range(6),['0','0.5z','z','1.5z','stop(z)','mean(v)'],rotation=35)
  ax.set_ylabel(ylabel)
axes[0].legend(fontsize=8)
fig.suptitle('Multimodal classification and simulated subsampling by reference value')
plt.tight_layout()
for fmt in ['png','pdf','svg']:plt.savefig(p/('centering.'+fmt),dpi=300,bbox_inches='tight')
print('PASS')
