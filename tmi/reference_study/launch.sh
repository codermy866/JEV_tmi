#!/usr/bin/env bash
set -eu
umask 077
cd "$(dirname "$0")/.."
p=private/reference_v1
mkdir -p "$p"
for i in 0 1; do
  if ! tmux has-session -t "=jev_ref_$i" 2>/dev/null; then
    tmux new-session -d -s "jev_ref_$i" "flock -n $p/worker$i.lock bash reference_study/start.sh $i train $i >>$p/worker$i.log 2>&1"
  fi
done
