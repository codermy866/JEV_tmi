set -eu
export CUDA_VISIBLE_DEVICES=$1
job(){
 for i in 1 2 3;do
  if python -u -m observation_sufficiency.run_conditional_study "$1" "$2" "$3" >>private/logs/train$1 2>&1;then return;fi
  echo "$(date -Iseconds),$1,$2,$3,$i" >>private/logs/errors
  sleep 15
 done
 exit 1
}
job "$1" inner projectedA
touch private/logs/inner$1
until [[ -f private/logs/inner0 && -f private/logs/inner1 ]];do sleep 10;done
job "$1" outer projectedA
touch private/logs/main$1
if python -m observation_sufficiency.run_conditional_study "$1" gate;then
 tags='towerA mirageB dinov2B'
 if [[ $1 == 1 ]];then tags='jev visionfmB';fi
 for tag in $tags;do job "$1" cross "$tag";done
fi
touch private/logs/done$1
