set -eu
source private/env
mkdir -p private/cross
for worker in 0 1; do
    tmux new-session -d -s "op_cross_${worker}" "source private/env; export CUDA_VISIBLE_DEVICES=$worker; flock -n private/logs/cross$worker.lock python -u -m operating.cross $worker > private/logs/cross$worker.log 2>&1 && touch private/logs/cross$worker.ok"
done
