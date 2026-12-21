#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")/.."
umask 077
python gpu_train.py 0 >gpu/0.log 2>&1 &
a=$!
python gpu_train.py 1 >gpu/1.log 2>&1 &
b=$!
wait "$a" && wait "$b"
