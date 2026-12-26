set -eu
export CUDA_VISIBLE_DEVICES=$1
job=$2
while [[ $(nvidia-smi -i "$1" --query-gpu=memory.free --format=csv,noheader,nounits) -lt 19500 ]];do sleep 60;done
for attempt in 1 2 3 4;do
 if python -u "decision_$job.py" "$1" >>"private/logs/$job$1.log" 2>&1;then touch "private/logs/$job$1.ok";exit 0;fi
 sleep 30
done
exit 1
