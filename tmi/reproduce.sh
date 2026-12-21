#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")"
for script in study mil hierarchy select_policy metrics finite finite_metrics attention matched robustness advanced comparisons figures workbook audit; do
    python "$script.py"
done
