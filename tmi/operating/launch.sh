set -euo pipefail
stage=$1
source private/env
sha256sum -c private/logs/hash
for worker in 0 1; do
    tmux new-session -d -s "op_${stage}_${worker}" "source private/env; export CUDA_VISIBLE_DEVICES=$worker; flock -n private/logs/gpu$worker.lock python -u -m operating.train $worker $stage > private/logs/${stage}$worker.log 2>&1 && touch private/logs/${stage}$worker.ok"
done
