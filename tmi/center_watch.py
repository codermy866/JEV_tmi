import time,csv,subprocess
from pathlib import Path
p=Path('private/logs')
with (p/'devices.csv').open('a') as f:
 w=csv.writer(f)
 if not f.tell():w.writerow(['time','gpu','memory_mib','load','total_fits'])
 while True:
  n=len(list(Path('private/ds').glob('*.npz')))
  for item in subprocess.check_output(['nvidia-smi','--query-gpu=index,memory.used,utilization.gpu','--format=csv,noheader,nounits'],text=True).splitlines():
   w.writerow([time.strftime('%F %T'),*map(int,item.split(',')),n])
  f.flush()
  if n>=360:break
  time.sleep(60)
