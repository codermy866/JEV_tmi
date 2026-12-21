#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")/.."
umask 077
python swap_train.py 0 >swap/0.log 2>&1 &
a=$!
python swap_train.py 1 >swap/1.log 2>&1 &
b=$!
wait "$a" && wait "$b"
