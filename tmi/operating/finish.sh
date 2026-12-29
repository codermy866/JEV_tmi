set -eu
source private/env
until [[ -f private/logs/extend0.ok && -f private/logs/extend1.ok ]]; do sleep 8; done
export CUDA_VISIBLE_DEVICES=0
flock -n private/logs/gpu0.lock python -u -m operating.remask
until [[ -s results/operating/summary.csv ]]; do sleep 5; done
python -m operating.threshold_uncertainty
