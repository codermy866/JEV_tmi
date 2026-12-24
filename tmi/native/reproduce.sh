#!/usr/bin/env bash
# From tmi: bash native/reproduce.sh STAGE. Private inputs and weights must exist.
set -euo pipefail
umask 077
source native_env.sh
: "${JEV_DATA_ROOT:?}" "${JEV_PHYSICAL_CACHE:?}" "${JEV_OCT_BASE:?}"
test -s private_colpo.npy
native_run(){
  local deps
  deps=$(echo "$JEV_DATA_ROOT"/190_auto*/.venv/lib/python3.11/site-packages)
  PYTHONPATH="$PWD/private/pyextra:$deps:$(echo "$JEV_DATA_ROOT"/196_con*)" \
  LD_LIBRARY_PATH="$(echo "$deps"/nvidia/*/lib|tr ' ' ':'):${LD_LIBRARY_PATH:-}" \
  PYTHONDONTWRITEBYTECODE=1 "${NATIVE_PYTHON:-private/python/cpython-3.11-linux-x86_64-gnu/bin/python3.11}" -u "$@"
}
case "$1" in
audit) python native_audit.py; python native_slots.py;;
tower) python native_cache.py; python native_pool.py;;
vision)
  for mode in A B;do
    for name in resnet50 convnext_tiny vit_b_16;do
      [[ "$name$mode" == vit_b_16B ]] || native_run native_backbones.py "$name" "$mode"
    done
    native_run native_dino.py "$mode"
    for name in mirage visionfm;do native_run native_medical.py "$name" "$mode";done
  done;;
mil)
  python native_mil.py jev uniform ABMIL uniform_reg fullvar exact max CLAM DSMIL DTFD MAMMOTH ASMIL_ema TransMIL
  python native_distill.py
  python native_modal.py
  python native_verify.py
  for m in ACMIL RRTMIL DGRMIL;do python native_external.py "$m";done
  python native_external.py report ACMIL RRTMIL DGRMIL;;
backbone) shift; for tag in "$@"; do python native_mil.py "$tag";done;;
replay) native_run native_replay.py; native_run native_repeat.py; python native_stability.py; python native_calibration.py;;
pilot) native_run native_pilot.py; native_run native_train.py; native_run native_screen.py
  python native_screen_summary.py
  native_run native_expand.py
  python native_confirm_report.py
  native_run native_controls.py
  native_run native_query.py;;
bare) native_run native_bare.py; python native_mil.py bare; python native_interaction.py;;
report) python native_rollup.py --replay --resources; python native_ci.py;;
*) echo 'audit tower vision mil backbone replay pilot bare report' >&2;exit 2;;
esac
