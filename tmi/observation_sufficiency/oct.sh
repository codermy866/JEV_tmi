set -eu
until [[ -f private/logs/main0 && -f private/logs/main1 ]];do sleep 15;done
python -u -c "from observation_sufficiency.evaluate import evaluate; evaluate([12,13,14,15,16,20,21,22,24,25,26,27,28,29,30,36,37,38,42],mode='oct',random=False)"
touch private/logs/octdone
