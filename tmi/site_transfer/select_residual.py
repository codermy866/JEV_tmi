from .select import D,b,np,pd,seeds,source,scalar
from .residual import extra
def run():
    rows=[];lock=[]
    for c in b.centers:
        for m in ['R4','Prior','Shrink']+extra:
            for s in seeds:
                i,f,_=source(m,c,s)
                for h in b.centers:
                    if h==c:continue
                    k=b.groups[i]==h
                    rows.append(dict(outer=c,held=h,seed=s,method=m,**scalar(b.y[i[k]],f[k])))
        t=pd.DataFrame(rows)
        g=t[(t.outer==c)&(t.method!='Placebo')].groupby('method')[['auc','nll']].mean()
        ok=g[g.auc>=g.loc['R4','auc']-.005]
        m=ok.nll.idxmin()
        if ok.loc['R4','nll']-ok.loc[m,'nll']<.005:m='R4'
        lock.append(dict(outer=c,choice=m,auc=g.loc[m,'auc'],nll=g.loc[m,'nll']))
    for label,x in [('risk_inner',rows),('risk_locked',lock)]:
        text=pd.DataFrame(x).to_csv(index=False)
        p=D/(label+'.csv')
        if p.exists():assert p.read_text()==text
        else:p.write_text(text)
    print(pd.DataFrame(lock))
if __name__=='__main__':run()
