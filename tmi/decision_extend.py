import decision_budget as d
from decision_data import *
from sampling_stats import W,interval,adjust
def run():
 d.dest=Path('private/extend');d.dest.mkdir(exist_ok=True)
 for mode in ['all','oct']:
  d.calc(['M06','D03','D04','D05','D06','D08','M01','M12','M14','M17','B09','B10','B05','B04'],mode)
 df=pd.concat(pd.read_csv(p) for p in d.dest.glob('*.csv'))
 h=df.groupby(['mode','method','matched','design','k']).mean(numeric_only=True).reset_index()
 h.to_csv(out/'supplement_budget.csv',index=False)
 rows=[]
 for (mode,m,matched,design),g in h.groupby(['mode','method','matched','design']):
  if m=='M06' or design!='random':continue
  with np.load(d.dest/f'{mode}.npz') as a:diff=a['M06'+str(matched)]-a[m+str(matched)]
  vals=sum(w@diff[b.groups==c]/w.shape[1] for c,w in W.items())/5
  rows.append(dict(method=m,mode=mode,matched=matched,improvement=np.mean([diff[b.groups==c].mean() for c in W]),**interval(vals)))
 adjust(pd.DataFrame(rows)).to_csv(out/'supplement_stability.csv',index=False)
if __name__=='__main__':run()
