import sampling_stats as s
from pathlib import Path
import tempfile,os
base=Path.cwd()
with tempfile.TemporaryDirectory(dir='private') as tmp:
 work=Path(tmp).resolve()
 (work/'private').mkdir()
 for folder in ['mil','sf_extra*','sf_external*']:
  for f in Path('private').glob(folder):
   (work/'private'/f.name).symlink_to(f.resolve())
 s.out=base/'results/sampling_final'
 os.chdir(work)
 s.run()
 os.chdir(base)
