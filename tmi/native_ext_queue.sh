#!/usr/bin/env bash
set -eu
for m in ACMIL RRTMIL DGRMIL;do
 while true;do
  for i in 1 0;do
    avail=$(nvidia-smi -i $i --query-gpu=memory.free --format=csv,noheader,nounits)
    if ((avail>=13800));then break 2;fi
  done
  sleep 10
 done
 echo "$m $i $(date)"
 CUDA_VISIBLE_DEVICES=$i python -u native_external.py "$m" >>private/$m.log 2>&1 || echo "failed $m"
done
python native_external.py report ACMIL RRTMIL DGRMIL
