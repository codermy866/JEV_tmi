set -eu
stage=$1
kind=$2
for worker in 0 1; do
    name=st_${stage}_${kind}_$worker
    module=train; if [[ "$kind" == qg ]]; then module=qg_control; fi
    if [[ "$kind" == risk ]]; then module=residual; fi
    tmux new-session -d -s "$name" "source private/env; export CUDA_VISIBLE_DEVICES=$worker; flock -n private/logs/$name.lock python -u -m site_transfer.$module $worker $stage $kind >> private/logs/$name.log 2>&1 && touch private/logs/$name.ok"
done
