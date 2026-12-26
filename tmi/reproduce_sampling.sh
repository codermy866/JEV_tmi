#!/usr/bin/env bash
# Run from tmi in a fresh worktree with the authorized cache mount and CUDA environment.
set -euo pipefail
source native_env.sh
: "${JEV_DATA_ROOT:?}" "${JEV_PHYSICAL_CACHE:?}" "${JEV_OCT_BASE:?}" "${JEV_OLD_PREFIX:?}" "${JEV_NEW_PREFIX:?}"
export SF_BASE=f247c43ea4ed7f4a023cca3c619344b1d539dee1
mkdir -p private/logs private/mil results/sampling_final
for f in private_colpo.npy private/lit/MAMMOTH/src/mammoth private/qwen_bf16_224 private/{projectedA,bare,visionfmB,mirageB,towerA,dinov2B,convnext_tinyA,resnet50A,vit_b_16A}.npy; do test -e "$f";done
if [[ -f private/logs/hash ]];then sha256sum -c private/logs/hash;else
 sha256sum private/projectedA.npy private_colpo.npy >private/logs/hash
fi
python test_sampling_operator.py -v
python sampling_check.py
python -c 'import native_verify as n;n.source()'
python sampling_solver.py
for i in 0 1;do
 (bash sampling_queue.sh "$i" && bash sampling_follow.sh "$i") >>"private/logs/gpu${i}_train.log" 2>&1 &
 pids[$i]=$!
done
python sampling_monitor.py &
mon=$!
wait "${pids[0]}"; wait "${pids[1]}"; wait "$mon"
test ! -s private/logs/failed
python sampling_stage_check.py
python sampling_amplitude.py
python sampling_masks.py
python sampling_diagnostics.py
python sampling_repeat.py
python sampling_stats.py
python sampling_finish.py
