set -eu
source private/env
for w in 0 1;do
    tmux new-session -d -s st_backbone_$w "source private/env; export CUDA_VISIBLE_DEVICES=$w; python -u -m site_transfer.backbone $w > private/logs/backbone$w 2>&1 && touch private/logs/backbone$w.ok"
done
until test -f private/logs/backbone0.ok && test -f private/logs/backbone1.ok; do sleep 5;done
python -m site_transfer.backbone stats
