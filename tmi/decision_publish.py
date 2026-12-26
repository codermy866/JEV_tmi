from decision_data import *
def run():
 a=pd.read_csv(out/'training_manifest.csv')
 assert len(a)==4235 and not a.duplicated(['tag','method','outer','mode','seed']).any()
 d=pd.read_csv('private/logs/timeline.csv')
 d[['time','GPU','memory','util','temp','complete']].to_csv(out/'gpu_timeline.csv',index=False)
 q=pd.read_csv(out/'paired_bootstrap.csv')
 q[(q.holm>=.05)|(q.delta<0)].to_csv(out/'negative_results.csv',index=False)
 for file,n in [('summary',106),('sampling_budget',2592),('supplement_budget',3024),('cross_fitted_regression',128),('numerical_validation',120),('paired_bootstrap',34)]:
  df=pd.read_csv(out/(file+'.csv'))
  assert len(df)==n,(file,len(df),n)
 for f in out.glob('*.csv'):
  a=pd.read_csv(f)
  assert not set(a)&{'patient','id','pid','ids','prediction','label','path','address','name'}
  assert not np.isinf(a.select_dtypes('number').to_numpy()).any()
 print('PASS')
if __name__=='__main__':run()
