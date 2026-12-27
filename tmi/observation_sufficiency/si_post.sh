set -eu
export CUDA_VISIBLE_DEVICES=$1
until [[ -f private/logs/main0 && -f private/logs/main1 ]]; do sleep 15;done
python -u -m observation_sufficiency.si_post "$1" main
touch private/logs/eval$1
until [[ -f private/logs/done$1 ]];do sleep 15;done
python -u -m observation_sufficiency.si_post "$1" cross
touch private/logs/post$1
