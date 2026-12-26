#!/usr/bin/env bash
# From a fresh tmi worktree with the authorized private/history snapshot, stage data and feature links.
set -euo pipefail
source native_env.sh
: "${JEV_DATA_ROOT:?}" "${JEV_PHYSICAL_CACHE:?}" "${JEV_OCT_BASE:?}"
mkdir -p private/{ds,logs} results/decision_sensitivity
test -r private/history/logs/hash
cp private/history/logs/hash private/logs/hash
sha256sum -c private/logs/hash
python -c 'import native_verify as n;n.source()'
python decision_phenomenon.py
python decision_ci.py
python decision_control.py
python decision_math.py
echo 4235 > private/logs/plan
for i in 0 1;do
 (export CUDA_VISIBLE_DEVICES=$i
 for n in 1 2 3 4;do
  if python -u decision_train.py "$i" >>"private/logs/gpu$i.log" 2>&1;then break;fi
  if [[ $n == 4 ]];then exit 1;fi
  sleep 30
 done
 if [[ $i == 1 ]];then bash decision_job.sh 1 spatial; bash decision_job.sh 1 scale;fi
 bash decision_job.sh "$i" cross) &
 p[$i]=$!
done
touch private/logs/gpu{0,1}.log
python decision_watch.py &
monitor=$!
wait "${p[0]}";wait "${p[1]}"
touch private/logs/finished
wait "$monitor"
python decision_stats.py
python decision_more.py
python decision_supplement.py
python decision_budget.py
python decision_extend.py
python decision_figures.py
python decision_publish.py
