set -eu
until [[ -f private/logs/postdone0 && -f private/logs/postdone1 ]];do sleep 15;done
python -m observation_sufficiency.diagnostics
python -u -m observation_sufficiency.stats
touch private/logs/analyzed
