from pathlib import Path
import subprocess,time,json,re,csv
p=Path('private/logs')
while True:
 files=[f for f in Path('private/ds').glob('*.npz') if '.tmp.' not in f.name]
 n=len(files);rows=[]
 for line in subprocess.check_output(['nvidia-smi','--query-gpu=index,memory.used,utilization.gpu,temperature.gpu','--format=csv,noheader,nounits'],text=True).splitlines():
  i,mem,u,temp=map(int,line.split(','))
  txt=(p/f'gpu{i}.log').read_text()
  jobs=re.findall(r'START (.+) (\d+)',txt)
  errors=re.findall('.*Error:.*',txt)
  job,pid=jobs[-1] if jobs else ('none',0)
  plan=int((p/'plan').read_text())
  rows.append(dict(time=time.strftime('%F %T'),GPU=i,memory=mem,util=u,temp=temp,job=job,pid=pid,complete=n,remaining=max(0,plan-n),eta_min=(time.time()-min(f.stat().st_mtime for f in files))*(plan-n)/60/n if n else None,error=errors[-1] if errors else ''))
 (p/'status.json').write_text(json.dumps(rows))
 with (p/'timeline.csv').open('a') as f:
  w=csv.DictWriter(f,fieldnames=rows[0])
  if f.tell()==0:w.writeheader()
  w.writerows(rows)
 if (p/'finished').exists():break
 time.sleep(60)
