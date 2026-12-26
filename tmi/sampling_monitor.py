import subprocess as sp,time,json,csv,re
from pathlib import Path
p=Path('private/logs')
start=min([x.stat().st_mtime for x in Path('private/mil').rglob('*.npz')]+[time.time()])
while True:
 rows=[]
 files=[f for d in [Path('private/mil'),*Path('private').glob('sf_*')] for f in d.rglob('*.npz') if '.tmp.' not in f.name]
 for line in sp.check_output(['nvidia-smi','--query-gpu=index,utilization.gpu,memory.used,temperature.gpu','--format=csv,noheader,nounits'],text=True).splitlines():
  i,u,m,t=map(int,line.split(','))
  log=(p/f'gpu{i}_train.log').read_text()
  jobs=re.findall('START (.*) (\\d+)',log)
  last,pid=jobs[-1] if jobs else ('waiting',0)
  errors=re.findall('.*(?:ERROR|Error:|Traceback).*',log)
  n=len(files)
  rows.append(dict(time=time.strftime('%F %T'),gpu=i,util=u,mem=m,temp=t,pid=pid,job=last,finished=n,remaining=max(0,3820-n),eta_min=round(max(0,3820-n)*(time.time()-start)/60/n,1) if n else None,error=errors[-1] if errors else ''))
 (p/'task_status.json').write_text(json.dumps(rows))
 with (p/'gpu_timeline.csv').open('a') as f:
  w=csv.DictWriter(f,fieldnames=rows[0])
  if not f.tell():w.writeheader()
  w.writerows(rows)
 if all((p/f'follow{i}').exists() for i in [0,1]):break
 time.sleep(60)
