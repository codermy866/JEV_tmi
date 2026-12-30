set -eu
source private/env
until test -f private/logs/st_outer_main_0.ok && test -f private/logs/st_outer_main_1.ok; do sleep 6;done
python -m site_transfer.calibration
until test -s results/site_transfer/summary.csv && test -s results/site_transfer/graph_paired.csv; do sleep 6;done
python -m site_transfer.verify
python -m site_transfer.figures
