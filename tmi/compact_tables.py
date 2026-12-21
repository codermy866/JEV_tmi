import pandas as pd
from pathlib import Path
p=Path("compact")
def table(key,by,file):
 d=pd.read_csv(p/(key+".csv"))
 assert not d.duplicated(by+["seed"]+([] if "center" in by else ["center"])).any()
 z=d.drop(columns=["seed","n"],errors="ignore").groupby(by).mean(numeric_only=True)
 z.to_csv(p/(file+".csv"))
 return z
m=table("mechanism",["method"],"RQ1_variance")
pd.read_csv("preview/design.csv").query("design!='optimized' and frames==36").to_csv(p/"RQ1_context.csv",index=False)
z=table("results",["frames","method"],"RQ2_budget")
table("cost",["method"],"RQ3_cpu")
v=table("results",["center","frames","method"],"RQ3_center")
assert len(v)==180 and z.loc[120].mae.max()<1e-9
print(z.loc[36][['mae','flip','auc','joint']])
print(pd.read_csv(p/'RQ2_pair.csv').head(8))
print(m.score_var)
