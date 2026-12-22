#!/usr/bin/env bash
# Run from tmi in an isolated worktree. One run per worktree.
set -euo pipefail
umask 077
: "${JEV_DATA_ROOT:?}" "${JEV_OLD_PREFIX:?}" "${JEV_NEW_PREFIX:?}" "${JEV_TIFF_ROOT:?}"
mkdir -p private
exec 9>private/physical.lock
flock -n 9 || exit 1
export PHYS_OUT=private/aggregate
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1
exec >>"private/run_$(date +%Y%m%d_%H%M%S).log" 2>&1
trap 'echo "error line $LINENO $(date)"' ERR
date
if [[ ! -f private_colpo.npy ]];then python audit_local.py; fi
python -u phys_tiff.py
python -u phys_read.py
python -u phys_surface.py
CUDA_VISIBLE_DEVICES=0 python -u phys_tokens.py &
token=$!
CUDA_VISIBLE_DEVICES=1 python -u phys_global.py &
global=$!
wait "$token"
python -u phys_local.py pool
python phys_check.py
python phys_audit.py
python phys_crop.py
wait "$global"
python phys_mechanism.py
CUDA_VISIBLE_DEVICES=1 python phys_support.py
CUDA_VISIBLE_DEVICES=0 python -u phys_local.py global128 tokenmean attention fixed neighbor randomregion vision fixedmatch &
left=$!
CUDA_VISIBLE_DEVICES=1 python -u phys_local.py aligned randomscan reverse identity position depth &
right=$!
wait "$left"
wait "$right"
python phys_eval.py
date
python phys_verify.py
