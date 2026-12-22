#!/bin/bash
set -eu
umask 077
while tmux has-session -t =site_budget_v1 2>/dev/null; do
  nvidia-smi --query-gpu=timestamp,index,utilization.gpu,memory.used,power.draw --format=csv,noheader,nounits >> private/site_budget_v1/gpu.csv
  sleep 2
done
