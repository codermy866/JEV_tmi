#!/bin/bash
set -euo pipefail
umask 077
mkdir -p private
exec 9>private/runner.lock
flock -n 9
trap 'echo error $LINENO $(date)' ERR
: "${JEV_PHYSICAL_CACHE:?}"
both(){
 CUDA_VISIBLE_DEVICES=0 python -u "$@" 0 & left=$!
 CUDA_VISIBLE_DEVICES=1 python -u "$@" 1 & right=$!
 wait "$left";wait "$right"
}
if [[ ${1:-} == encoding ]];then
 python cov_math.py
 CUDA_VISIBLE_DEVICES=0 python -u cov_encode.py 0 984 2 & left=$!
 CUDA_VISIBLE_DEVICES=1 python -u cov_encode.py 1 984 2 & right=$!
 wait "$left";wait "$right"
else
 while tmux has-session -t =covenc0 2>/dev/null || tmux has-session -t =covenc1 2>/dev/null;do sleep 10;done
fi
test "$(ls private/views/[0-9]*.npz|wc -l)" = 984
CUDA_VISIBLE_DEVICES=0 python -u cov_train.py smoke 0
both cov_train.py inner
python cov_eval.py lock
both cov_train.py outer
python cov_geometry.py
python cov_eval.py report
date
