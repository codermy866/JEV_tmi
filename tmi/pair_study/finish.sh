#!/usr/bin/env bash
# Starts after the two main workers. A failed step can be resumed independently.
set -euo pipefail
cd "$(dirname "$0")/.."
umask 077
base=private/pair_v1
mkdir -p "$base/logs"
exec 9>"$base/report.lock"
flock -n 9
source private/env
export OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 OMP_NUM_THREADS=1 CUDA_VISIBLE_DEVICES=1
run_step() {
  local marker="$1"
  shift
  if [[ ! -f "$base/$marker.ok" ]]; then
    echo "$(date -Is) $marker"
    python -u -m "$@"
    touch "$base/$marker.ok"
  fi
}
wait_for_fits() {
  local tag="$1" count="$2"
  while [[ $(find "$base/fits" -name "${tag}_*.npz" ! -name "*.tmp.npz" | wc -l) -lt $count ]]; do
    if ! tmux has-session -t jev_pair_0 2>/dev/null && ! tmux has-session -t jev_pair_1 2>/dev/null; then
      echo "Workers exited before expected fits. Inspect logs." >&2
      exit 1
    fi
    sleep 10
  done
}
wait_for_fits common 384
run_step common_check pair_study.verify common
run_step common_stats pair_study.report common
test -e "$base/recheck.ok"
run_step score pair_study.transfer
run_step external_stats pair_study.report external
run_step decomposition pair_study.decompose
wait_for_fits internal 360
run_step internal_stats pair_study.report internal
run_step verification pair_study.verify all
echo "$(date -Is) verified"
