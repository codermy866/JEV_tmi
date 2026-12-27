set -euo pipefail
source native_env.sh
mkdir -p private/{logs,ds} results/centering
sha256sum -c private/logs/hash
python center_watch.py &
monitor=$!
declare -A fits
for f in V A;do
 (export CUDA_VISIBLE_DEVICES=0
 if [[ $f == A ]];then export CUDA_VISIBLE_DEVICES=1;fi
 for k in 1 2 3 4;do
  if python -u center_fit.py "$f" >>"private/logs/$f.log" 2>&1;then exit 0;fi
  sleep 20
 done
 exit 1) &
 fits[$f]=$!
done
wait "${fits[V]}"
wait "${fits[A]}"
test "$(find private/ds -name '*.npz'|wc -l)" = 360
python -u center_eval.py
python center_matched.py
wait "$monitor"
python center_report.py
