set -eu
source private/env
until test -s results/site_transfer/locked.csv && test -f private/logs/st_inner_risk_0.ok && test -f private/logs/st_inner_risk_1.ok;do sleep 5; done
python -m site_transfer.select_residual
bash site_transfer/launch.sh outer risk
