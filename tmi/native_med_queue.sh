#!/usr/bin/env bash
set -eu
for tag in mirageA visionfmA mirageB visionfmB;do
  until test -s private/$tag.npy && ! tmux has-session -t =nv_queue 2>/dev/null || { test -s private/$tag.npy && test "$(nvidia-smi -i 1 --query-gpu=memory.free --format=csv,noheader,nounits)" -ge 11200 && test "$(nvidia-smi -i 1 --query-gpu=memory.free --format=csv,noheader,nounits)" -lt 15500; }; do sleep 20; done
  while true;do
    for i in 1 0;do
      avail=$(nvidia-smi -i $i --query-gpu=memory.free --format=csv,noheader,nounits)
      if ((avail>11200));then break 2;fi
    done
    sleep 20
  done
  echo "$tag $i $(date)"
  CUDA_VISIBLE_DEVICES=$i python -u native_mil.py "$tag" >>private/$tag.log 2>&1 || echo "failed $tag"
done
