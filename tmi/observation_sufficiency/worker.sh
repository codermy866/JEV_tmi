set -eu
export CUDA_VISIBLE_DEVICES=$1
log=private/logs/train$1
job(){
 for attempt in 1 2 3 4;do
  if python -u -m observation_sufficiency.train "$1" "$2" "$3" >>"$log" 2>&1;then return 0;fi
  echo "$(date -Iseconds),$1,$2,$3,$attempt" >>private/logs/errors
  sleep 30
 done
 return 1
}
job "$1" inner projectedA
touch private/logs/inner$1
until [[ -f private/logs/inner0 && -f private/logs/inner1 ]];do sleep 15;done
job "$1" outer projectedA
touch private/logs/main$1
if python -c 'import glob,json; d=[json.load(open(f)) for f in glob.glob("private/osl/lock*.json")]; assert len(d)==5; exit(not(sum(x["auc"] for x in d)>=-.025 and sum(x["ca"] for x in d)>0))';then
 tags='towerA mirageB dinov2B'
 if [[ $1 == 1 ]];then tags='jev visionfmB';fi
 for tag in $tags;do job "$1" cross "$tag";done
fi
touch private/logs/done$1
