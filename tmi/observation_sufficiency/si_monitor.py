from pathlib import Path
import csv,numpy as np,pandas as pd,subprocess,time
d=Path('results/selective_invariance');l=Path('private/logs')
rows={};trace=[]
while True:
 done=all((l/f'done{i}').exists() for i in [0,1])
 for p in sorted(Path('private/si').glob('*.npz')):
  if p.stem.startswith('eval_') or '.tmp' in p.name or p.stem in rows:continue
  with np.load(p) as a:
   r={k:a[k].item() for k in ['method','version','seconds','peak','grad','params','seed','start','end']}
   assert np.isfinite(a['z']).all() and len(a['ids'])==len(set(a['ids'])) and (Path('private/ck')/(p.stem+'.pt')).exists()
   rows[p.stem]=dict(job=p.stem,**r)
   for x in a['trace']:trace.append([p.stem,r['method'],*x[:6],x[6],x[7] if len(x)==10 else np.nan,x[-2] if len(x)==10 else x[-1],x[-1] if len(x)==10 else np.nan])
 if rows:
  a=pd.DataFrame(rows.values()).sort_values('start');a.to_csv(d/'training_manifest.csv',index=False)
  a[['job','start','end']].to_csv(d/'completed_jobs.csv',index=False)
  pd.DataFrame(trace,columns='job m epoch ratio multiplier full octloss auxiliary violation1 violation2 mu1 mu2'.split()).to_csv(d/'gradient_matching.csv',index=False)
 with (d/'gpu_timeline.csv').open('a') as f:
  w=csv.writer(f,lineterminator='\n')
  if not f.tell():w.writerow(['time','gpu','used_mib','util_pct','temp','completed'])
  for line in subprocess.check_output(['nvidia-smi','--query-gpu=index,memory.used,utilization.gpu,temperature.gpu','--format=csv,noheader,nounits'],text=True).splitlines():w.writerow([time.strftime('%F %T'),*map(int,line.split(',')),len(rows)])
 e=l/'errors';(d/'failed_jobs.csv').write_text('time,gpu,phase,tag,attempt\n'+(e.read_text() if e.exists() else ''))
 (d/'progress.md').write_text(f"主队列完成 {len(rows)} 次拟合，已锁定 {len(list(Path('private/si').glob('lock*')))}/5 折。训练完成标记 {done}。\n")
 if done:break
 time.sleep(30)
