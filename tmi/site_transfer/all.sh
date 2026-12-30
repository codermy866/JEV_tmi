set -eu
source private/env
for stage in inner outer; do
    for kind in main qg risk; do
        for worker in 0 1; do
            n=st_${stage}_${kind}_$worker
            until test -f "private/logs/$n.ok"; do
                tmux has-session -t "=$n" 2>/dev/null || { echo "Check private/logs/$n.log";exit 1; }
                sleep 8
            done
        done
    done
    if [[ $stage == inner ]]; then
        python -m site_transfer.select
        python -m site_transfer.select_residual
        bash site_transfer/launch.sh outer main
        bash site_transfer/launch.sh outer qg
        bash site_transfer/launch.sh outer risk
    fi
done
python -m site_transfer.analyze
