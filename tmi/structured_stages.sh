#!/bin/bash
set -euo pipefail
both(){
 CUDA_VISIBLE_DEVICES=0 python -u "$@" 0 & a=$!
 CUDA_VISIBLE_DEVICES=1 python -u "$@" 1 & b=$!
 wait "$a";wait "$b"
}
both structured_base.py
both structured_features.py
CUDA_VISIBLE_DEVICES=0 python -u structured_joint.py
CUDA_VISIBLE_DEVICES=1 python -u structured_probe.py
both structured_screen.py screen
both structured_screen.py outer
python structured_margin_check.py
python structured_report.py
python structured_shrinkage.py
python structured_verify.py
python structured_release.py
