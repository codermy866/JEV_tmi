set -eu
export CUDA_VISIBLE_DEVICES=$1
until [[ -f private/logs/main0 && -f private/logs/main1 ]];do sleep 10;done
python -u - "$1" <<'PY'
import sys
from observation_sufficiency.evaluate import *
i=int(sys.argv[1])
evaluate([40,*range(12,31),36,37,38,42][i::2])
evaluate([40,6,2,23,17,18,19][i::2],mode='oct',random=False)
PY
until [[ -f private/logs/done$1 ]];do sleep 10;done
python -u - "$1" <<'PY'
import sys
from observation_sufficiency.evaluate import *
for tag in [['towerA','mirageB','dinov2B'],['jev','visionfmB']][int(sys.argv[1])]:
 if list(cache.glob(tag+'_all*')):evaluate([2,4,6,7,12,14,40,23],tag,random=False)
PY
touch private/logs/postdone$1
