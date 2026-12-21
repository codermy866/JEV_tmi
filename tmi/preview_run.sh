#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")"
mkdir -p preview
python preview_meta.py
python preview_pixels.py
python preview_teacher.py
python predictive_jev.py meta pixel prefix
python preview_eval.py meta pixel prefix
python preview_design.py
python preview_controls.py
python preview_bridge.py
python preview_gate.py
python preview_audit.py
