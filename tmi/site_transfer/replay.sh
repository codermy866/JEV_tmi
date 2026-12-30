set -eu
source private/env
for w in 0 1;do
    until test -f private/logs/st_outer_main_$w.ok; do sleep 8; done
    tmux new-session -d -s st_replay_$w "source private/env; export CUDA_VISIBLE_DEVICES=$w; python -u -m site_transfer.intervene $w > private/logs/replay$w 2>&1 && touch private/logs/replay$w.ok"
done
until test -f private/logs/replay0.ok && test -f private/logs/replay1.ok; do sleep 6; done
python -m site_transfer.intervene stats
