#!/usr/bin/env bash
# Start in tmi with the archive and CUDA environment already configured.
set -euo pipefail
umask 077
run=${1:-$(date +%Y%m%d_%H%M%S)}
mkdir -p logs
export CUDA_VISIBLE_DEVICES=0,1 OMP_NUM_THREADS=4
exec >>"logs/driver_$run.log" 2>&1
trap 'echo FAILED $LINENO $(date)' ERR
date
python jev_interval.py check
until gpu=$(nvidia-smi --query-gpu=index,memory.used --format=csv,noheader,nounits | awk -F, '$1<2 && $2<200 {print $1; exit}') && [[ -n "$gpu" ]]; do sleep 10; done
CUDA_VISIBLE_DEVICES="$gpu" python jev_interval.py smoke
for stage in pilot full;do
 date
 python -u jev_interval.py "$stage" --gpus 2 --out "private/${stage}_$run" 2>&1 | tee -a "logs/${stage}_$run.log"
 date
done
echo COMPLETE
