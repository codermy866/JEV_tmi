#!/bin/bash
set -euo pipefail
umask 077
mkdir -p private
: "${JEV_DATA_ROOT:?}" "${JEV_PHYSICAL_CACHE:?}"
exec 8>private/pipeline.lock
flock -n 8
exec >>"private/pipeline_$(date +%Y%m%d_%H%M%S).log" 2>&1
trap 'echo error $LINENO $(date)' ERR
test -f private_colpo.npy || python audit_local.py
python predictive_audit.py
if [[ ! -f private/private_predictions.npz ]];then (cd private && python -u ../../benchmark.py);fi
both(){
 CUDA_VISIBLE_DEVICES=0 python -u "$@" 0 & left=$!
 CUDA_VISIBLE_DEVICES=1 python -u "$@" 1 & right=$!
 wait "$left";wait "$right"
}
both predictive_cache.py
python -u predictive_evidence.py
both predictive_search.py inner
both predictive_prune.py
both predictive_search.py outer
python predictive_report.py
both predictive_intervention.py
python predictive_intervention.py report
python predictive_validate.py
