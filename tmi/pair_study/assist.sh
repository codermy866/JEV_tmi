#!/usr/bin/env bash
set -eu
cd "$(dirname "$0")/.."
umask 077
base=private/pair_v1
for i in 0 1; do
  tmux new-session -d -s "jev_late_$i" "source private/env; export CUDA_VISIBLE_DEVICES=$i OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 OMP_NUM_THREADS=1; flock -n $base/late$i.lock python -u -m pair_study.backfill $i >>$base/logs/late$i 2>&1"
done
