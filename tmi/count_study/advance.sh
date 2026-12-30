#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")/.."
source private/env
umask 077
for i in 0 1; do
    n=count_v1_inner_$i
    until test -e "private/count_v1/$n.ok"; do
        tmux has-session -t "=$n" 2>/dev/null || { echo "$n incomplete"; exit 1; }
        sleep 5
    done
done
python -u -m count_study.select
bash count_study/launch.sh outer
