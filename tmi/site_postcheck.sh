#!/bin/bash
set -euo pipefail
umask 077
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1
d=private/site_budget_v1
while tmux has-session -t =site_budget_v1 2>/dev/null; do sleep 3; done
test -s results/site_budget_v1/COMPLETE
head -7 "$d/manifest" | sha256sum -c -
python -u site_verify.py
python -u site_intervals.py
echo 'PASS intervals'
