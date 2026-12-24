#!/usr/bin/env bash
set -euo pipefail
umask 077
free_gpu(){
    for i in 1 0; do
        free=$(nvidia-smi -i "$i" --query-gpu=memory.free --format=csv,noheader,nounits)
        if ((free >= $1));then echo "$i";return;fi
    done
    return 1
}
while tmux has-session -t =nv_mil 2>/dev/null;do sleep 15;done
source private/milstart
for step in $(seq 1 600);do
    pending=0
    for tag in resnet50A towerA projectedA convnext_tinyA vit_b_16A dinov2A resnet50B convnext_tinyB dinov2B;do
        if [[ $(find private/mil -name "${tag}_*.npz"|wc -l) == 150 ]];then continue;fi
        pending=1
        [[ -s private/$tag.npy ]] || continue
        card=$(free_gpu 15500) || continue
        echo "$(date) $tag $card"
        CUDA_VISIBLE_DEVICES=$card python -u native_mil.py "$tag" >>"private/$tag.log" 2>&1 || echo "failed $tag"
    done
    if ((pending == 0));then break;fi
    sleep 30
done
