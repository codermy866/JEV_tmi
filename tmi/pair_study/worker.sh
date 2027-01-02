#!/usr/bin/env bash
set -e
umask 077
source private/env
export CUDA_VISIBLE_DEVICES="$1" OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 OMP_NUM_THREADS=1
base=private/pair_v1
exec 9>"$base/worker$1.lock"
flock -n 9
if test ! -f "$base/worker$1.ok"; then
  python -u -m pair_study.train "$1"
  touch "$base/worker$1.ok"
fi
