set -eu
source private/env
until [[ -f private/logs/base0.ok && -f private/logs/base1.ok ]];do sleep 8; done
python -u -m operating.eval base
until [[ -f private/logs/extend0.ok && -f private/logs/extend1.ok ]];do sleep 8; done
python -u -m operating.eval all
python -u -m operating.statistics
python -u -m operating.decompose
