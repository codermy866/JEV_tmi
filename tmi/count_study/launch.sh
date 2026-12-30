#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")/.."
source private/env
umask 077
stage=${1:?choose inner or outer}
[[ "$stage" == inner || "$stage" == outer ]]
mkdir -p private/count_v1
for i in 0 1; do
    name="count_v1_${stage}_$i"
    tmux new-session -d -s "$name" "source private/env; umask 077; export CUDA_VISIBLE_DEVICES=$i; flock -n private/count_v1/$name.lock python -u -m count_study.train $stage $i >>private/count_v1/$name.log 2>&1 && touch private/count_v1/$name.ok"
done
