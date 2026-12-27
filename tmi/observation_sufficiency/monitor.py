from .data import *
import time,subprocess,csv
logs=Path('private/logs')
while True:
 rows=[]
 for f in cache.glob('*.npz'):
  if f.stem.startswith(('eval-','coco-')) or '.tmp' in f.name:continue
  with np.load(f) as d:
   rows.append(dict(job=f.stem,**{k:d[k].item() for k in ('version','method','seed','start','end','seconds','peak','init','grad')}))
 if rows:
  a=pd.DataFrame(rows).sort_values('start')
  a.to_csv(out/'training_manifest.csv',index=False);a[['job','start','end']].to_csv(out/'completed_jobs.csv',index=False)
 e=logs/'errors'
 (out/'failed_jobs.csv').write_text('time,device,phase,tag,attempt\n'+(e.read_text() if e.exists() else ''))
 with (out/'gpu_timeline.csv').open('a') as f:
  w=csv.writer(f,lineterminator='\n')
  if not f.tell():w.writerow(['time','gpu','used_mib','util_pct','temp','completed'])
  for l in subprocess.check_output(['nvidia-smi','--query-gpu=index,memory.used,utilization.gpu,temperature.gpu','--format=csv,noheader,nounits'],text=True).splitlines():
   w.writerow([time.strftime('%F %T'),*map(int,l.split(',')),len(rows)])
 (out/'progress.md').write_text(f'已完成 {len(rows)} 项拟合。源侧锁定 {len(list(cache.glob("lock*")))}/5。正式评估状态见最终报告。\n')
 if all((logs/f'done{i}').exists() for i in [0,1]):break
 time.sleep(60)
