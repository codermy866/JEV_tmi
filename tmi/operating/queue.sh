set -eu
source private/env
python -m operating.projection
until [[ -f private/logs/base0.ok && -f private/logs/base1.ok ]];do sleep 8; done
for worker in 0 1; do
    tmux new-session -d -s "op_extension_${worker}" "source private/env; export CUDA_VISIBLE_DEVICES=$worker; flock -n private/logs/gpu$worker.lock python -u -m operating.extend $worker > private/logs/extend$worker.log 2>&1 && touch private/logs/extend$worker.ok"
done
