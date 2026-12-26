#!/bin/bash
set -eu
export CUDA_VISIBLE_DEVICES=$1
run(){
 for i in 1 2 3 4;do
 python -u native_mil.py "$@" && return 0
 echo "ERROR $* attempt=$i"; sleep 25
 done
 exit 1
}
if [[ $1 == 0 ]];then
 run projectedA si_fullvar global_matched random_fullvar kl_identity
 run projectedA uniform ABMIL uniform_reg fullvar exact fv5 fixed global entropy temp l2
 run projectedA DSMIL CLAM DTFD
else
 run projectedA kl_site kl_spatial kl_shuffled kl_spatial_si
 run projectedA alternating window balanced smooth stable
 run projectedA TransMIL ASMIL_ema
fi
touch private/logs/done$1
