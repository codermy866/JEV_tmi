from .subspace import *
import sys
def register():
 cfg=dict(base='f8caf1e8f2e5e4d6b8cd64dc9434ce4670616a34',split=json.loads((out/'preregistered_protocol.yaml').read_text())['patient_split_hash'],seeds=seeds,epochs=20,batch=64,adamw=[.00012,.02],round1=one,round2=two,matching='mean auxiliary/CE gradient norm over three shared initial batches, target R4 x 0.1',primary='AUROC',mechanism='mean absolute OCT logit shift in +normalized within gradient direction radius 0.1',radii=[.01,.1,1.],H='mean positive NLL change at k5 128 shared draws',statistics='10000 paired patients within center/class, equal hospitals, seed mean; Holm per family',comparisons={'effectiveness':['R0','Entropy','Smooth','R10','Weighted'],'mechanism':['R3m','R5m','R6m','R8m','R9m','R7m','b25','b50']},limits='90 + 45; exploratory only, no tuning',round2_gate='complete beta intervention and per-epoch grouping only after verified first round')
 if not (D/'protocol.yaml').exists():(D/'protocol.yaml').write_text(json.dumps(cfg,indent=2)+'\n')
 pd.DataFrame([['A','better discrimination vs attention plus advantage over matched global and random and preserved probe'],['B','attention advantage but insufficient selective evidence'],['C','comparable shrinkage and uniform controls'],['D','heterogeneous representation or center effects'] ],columns=['claim','required']).to_csv(D/'claim_evidence_plan.csv',index=False)
def verify(n):
 files=list(P.glob('fit*.npz'));assert len(files)==n
 rows=[]
 for f in files:
  _,c,s,m=f.stem.split('_')
  with np.load(f) as a:
   assert np.isfinite(a['z']).all() and np.isfinite(a['logs']).all()
   assert np.array_equal(a['ids'],np.flatnonzero(b.groups==c))
   for e,l,r in a['logs']:rows.append(dict(center=c,seed=s,m=m,epoch=e,cls=l,aux=r,ratio=r/l,coef=a['coef'].item(),seconds=a['elapsed'].item(),peak=a['peak'].item()))
 pd.DataFrame(rows).to_csv(D/'gradient_log.csv',index=False)
if __name__=='__main__':
 if len(sys.argv)==1:register()
 else:verify(int(sys.argv[1]))
