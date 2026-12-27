from pathlib import Path
import matplotlib as mpl
mpl.use('Agg')
import matplotlib.pyplot as plt
import numpy as np,pandas as pd
out=Path('results/observation_sufficiency')
def get(name):return pd.read_csv(out/(name+'.csv'))
def main(a):return a[(a.tag=='projectedA')&(a['mode']=='all')]
mpl.rcParams.update({'font.family':'DejaVu Sans','font.size':8,'axes.spines.top':False,'axes.spines.right':False,'pdf.fonttype':42,'axes.axisbelow':True,'axes.titlelocation':'left','axes.titleweight':'bold','axes.labelcolor':'#162a40','axes.edgecolor':'#91a0ac','legend.frameon':False})
navy,teal,red,gold='#214870','#008274','#b24433','#c48114'
def fig(title):
 global f,a
 f,a=plt.subplots(figsize=(6.85,3.22),layout='constrained')
 a.set_title(title,pad=11);a.grid(axis='y',alpha=.21)
def save(i):
 for ext in ['pdf','svg','png']:
  p=out/f'Figure{i}.{ext}'
  f.savefig(p,dpi=600)
  if ext=='svg':p.write_text('\n'.join(l.rstrip() for l in p.read_text().splitlines())+'\n')
 plt.close(f)
def run():
 p=get('phenomenon_summary').set_index('m')
 h=main(get('summary')).set_index('m')
 d=main(get('budget_curve'))
 methods=[2,6,7,40];names=['ABMIL','FullVar 0.1','FullVar 0.5','Source-selected'];colors=[navy,teal,gold,red]
 x=np.arange(4)
 fig('A   |   What predicts the effect of deleting one frame?')
 for j,(k,label) in enumerate([('att_drop','Attention'),('g_drop','Absolute sensitivity')]):
  a.bar(x+(j-.5)*.31,p.loc[methods,k],.30,color=[navy,teal][j],label=label)
 a.set(xticks=x,xticklabels=names,ylim=(0,1.25),ylabel='Mean within-patient Spearman correlation');a.legend(ncol=2);save(1)
 fig('Schematic   |   Retrospective certification and training')
 a.set_axis_off();a.set(xlim=(0,1),ylim=(0,1))
 def box(x,y,label,c):
  a.text(x,y,label,ha='center',va='center',color=c,fontsize=8.5,bbox=dict(boxstyle='round,pad=.7',fc='#f6f9fb',ec=c))
 def arrow(x,y,r,s):a.annotate('',xy=(r,s),xytext=(x,y),arrowprops=dict(arrowstyle='->',color=navy))
 box(.13,.70,'12 sites × 10 frames\nFrozen embeddings',navy)
 box(.48,.70,'Shared frame head\nScores and values',navy)
 box(.84,.70,'Add fixed prior\nSigned evidence',navy)
 arrow(.27,.70,.34,.70);arrow(.62,.70,.72,.70)
 box(.84,.23,'Sort within site\nPrefix sums at zero',teal)
 box(.48,.23,'Worst subset search\nRecompute margin',red)
 box(.13,.23,'Full loss + optional\nrobust penalty',red)
 arrow(.84,.55,.84,.4);arrow(.73,.57,.57,.39);arrow(.34,.23,.26,.23)
 a.text(.84,.01,'All-budget certificates',color=teal,ha='center')
 a.text(.30,.01,'Training with fixed active subset',color=red,ha='center')
 save(2)
 fig('B   |   Random flip probability and existence of a flipping subset')
 for j,(k,label) in enumerate([('flip','Random flip'),('unstable','Any flip'),('miss','Any flip missed by draws')]):
  a.bar(x+(j-1)*.24,100*p.loc[methods,k],.23,color=[teal,navy,red][j],label=label)
 a.set(xticks=x,xticklabels=names,ylabel='Percent at 5 frames per site');a.legend()
 a.set_xlabel('512 draws per seed except FullVar 0.5 (128 draws)');save(3)
 fig('C   |   Minimum budget guaranteeing correct classification')
 q=main(get('minimum_budget'))
 for j,m in enumerate(methods):a.bar(np.arange(1,12)+.19*(j-1.5),100*q[q.m==m].mass,.18,color=colors[j],label=names[j])
 a.set(xticks=np.arange(1,12),xticklabels=[*range(1,11),'Failed'],ylabel='Patient share (%)',xlabel='Frames per site     ·     Failed includes full-input errors');a.legend();save(4)
 fig('D   |   Correct for every admissible subset')
 for m,c,n in zip(methods,colors,names):
  u=d[d.m==m];a.plot(u.k,100*u.ca,'o-',ms=3,color=c,label=n)
 a.set(xticks=range(1,11),ylabel='Certified accuracy (%)',xlabel='Frames retained per site');a.legend();save(5)
 fig('E   |   Classification and retrospective budget trade-off')
 sub=h.loc[[2,3,4,5,6,7,8,9,10,12,14,*range(17,28),40]]
 a.scatter(sub.K,sub.auc,color='#94a8ba',s=16)
 frontier=sub.sort_values('K');frontier=frontier[frontier.auc.cummax()==frontier.auc]
 a.step(frontier.K,frontier.auc,where='post',lw=1,color=teal)
 for j,m in enumerate(methods):
  pt=h.loc[m];a.scatter(pt.K,pt.auc,color=colors[j],s=32,label=names[j])
 a.set(xlabel='Mean minimum budget (failure coded 11, lower is better)',ylabel='Full-input AUROC');a.legend(loc='lower left',ncol=2);a.margins(y=.18);save(6)
 c=get('centers').query('mode=="all"');v=c[c.m==40].set_index(['tag','center']).ca5-c[c.m==6].set_index(['tag','center']).ca5
 tab=v.unstack()*100
 fig('F   |   Certified accuracy gain over FullVar 0.1 (percentage points)')
 a.grid(False);lim=max(.1,abs(tab.values).max())
 im=a.imshow(tab,cmap='RdBu',aspect='auto',vmin=-lim,vmax=lim)
 for (i,j),u in np.ndenumerate(tab.values):a.text(j,i,f'{u:+.2f}',ha='center',va='center',color='white' if abs(u)>lim*.54 else '#102637')
 a.set(xticks=range(len(tab.columns)),xticklabels=tab.columns,yticks=range(len(tab)),yticklabels=tab.index)
 f.colorbar(im,ax=a);save(7)
if __name__=='__main__':run()
