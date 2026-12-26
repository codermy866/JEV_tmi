set -eu
export CUDA_VISIBLE_DEVICES=$1
run(){
 for attempt in 1 2 3 4;do
 python -u sampling_research.py "$@" && return 0
 echo "ERROR $* $attempt";sleep 30
 done
 echo "$*" >>private/logs/failed
}
until test -f private/logs/done$1;do sleep 30;done
if [[ $1 == 0 ]];then
 run inner
 for tag in towerA bare visionfmB dinov2B vit_b_16A;do run cross $tag;done
else
 run extra
 run external
 for tag in jev mirageB resnet50A convnext_tinyA;do run cross $tag;done
fi
touch private/logs/follow$1
