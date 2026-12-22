#!/usr/bin/env bash
set -euo pipefail
umask 077
: "${JEV_DATA_ROOT:?load the structured study environment}"
: "${JEV_PHYSICAL_CACHE:?}" "${JEV_OCT_BASE:?}"
test -f private_colpo.npy
test -f ../benchmark.py
test -f structured_base.py
d=private/site_budget_v1
mkdir -p "$d"
exec 9>"$d/run.lock"
flock -n 9
exec >>"$d/run.log" 2>&1
trap 'echo "failed line $LINENO" >&2' ERR
date
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1
sha256sum site_budget.py structured_base.py jev_interval.py phys_global.py study.py ../benchmark.py private_colpo.npy > "$d/current"
printf '%s\n' "$JEV_DATA_ROOT" "$JEV_PHYSICAL_CACHE" "$JEV_OCT_BASE" >> "$d/current"
if test -f "$d/manifest"; then cmp "$d/manifest" "$d/current"; else cp "$d/current" "$d/manifest"; fi
python site_budget.py check
python - <<'PY'
import torch, structured_base as b
assert torch.cuda.device_count()>=2
assert len(b.centers)==5 and len(b.y)==984 and sum(b.y)==303
print(torch.__version__, b.BASE)
PY
for stage in inner outer; do
  CUDA_VISIBLE_DEVICES=0 python -u site_budget.py "$stage" 0 & p=$!
  CUDA_VISIBLE_DEVICES=1 python -u site_budget.py "$stage" 1 & q=$!
  rc=0
  wait "$p" || rc=1
  wait "$q" || rc=1
  test "$rc" = 0
done
python site_budget.py report
date
