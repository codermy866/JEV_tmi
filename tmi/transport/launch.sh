#!/usr/bin/env bash
set -eu
cd "$(dirname "$0")/.."
umask 077
mkdir -p private/transport_v1/{pixels,features,logs,fits}
run_job() {
    local job="$1" card="$2" command="$3"
    tmux new-session -d -s "jev_$job" "source private/env; export CUDA_VISIBLE_DEVICES=$card; flock -n private/transport_v1/$job.lock python -u -m $command >>private/transport_v1/logs/$job 2>&1 && touch private/transport_v1/$job.ok"
}
case "$1" in
    pages) run_job pages 0 transport.pages ;;
    encode) for i in 0 1; do run_job "encode$i" "$i" transport.encode; done ;;
    fit) for i in 0 1; do run_job "fit$i" "$i" "transport.train $i"; done ;;
    *) exit 1 ;;
esac
