#!/usr/bin/env bash
set -eu
cd "$(dirname "$0")/.."
umask 077
base=private/pair_v1
mkdir -p "$base"/{fits,logs}
for i in 0 1; do
  tmux new-session -d -s "jev_pair_$i" "bash pair_study/worker.sh $i >>$base/logs/worker$i 2>&1"
done
