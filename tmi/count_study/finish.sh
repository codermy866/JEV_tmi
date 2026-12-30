#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")/.."
source private/env
umask 077
for i in 0 1; do
    n=count_v1_outer_$i
    until test -e "private/count_v1/$n.ok"; do
        if ! tmux has-session -t "=$n" 2>/dev/null && ! tmux has-session -t '=count_v1_next' 2>/dev/null; then
            test -e "private/count_v1/$n.ok" || { echo "$n incomplete"; exit 1; }
        fi
        sleep 5
    done
done
export CUDA_VISIBLE_DEVICES=1
flock -n private/count_v1/report.lock python -u -m count_study.report
touch private/count_v1/report.ok
