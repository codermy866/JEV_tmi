#!/bin/bash
while kill -0 "${1:?}" 2>/dev/null; do
 nvidia-smi --query-gpu=timestamp,index,uuid,utilization.gpu,memory.used,power.draw --format=csv,noheader,nounits >> private/gpu.csv
 nvidia-smi --query-compute-apps=timestamp,gpu_uuid,pid,used_memory --format=csv,noheader,nounits >> private/pids.csv
 sleep 1
done
