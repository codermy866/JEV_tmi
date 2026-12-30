# Source hospitals, scan topology and operating points

Start in an independent worktree of JEV_tmi at 387abbf with the site_transfer code added. The same authorized private environment as tmi/operating is needed. Keep its private/start, private/env, private/logs/hash, original dataset roots, projectedA.npy cache, private_colpo.npy, and previous caches available. Link the preceding operating-point worktree's private/runs as private/past, read-only. Use a new private/exp directory. No private files are provided in Git.

Use two free RTX A6000s and tmux. Obtain the official external baseline in a private dependency directory, including the upstream license.

```bash
source private/env
mkdir -p private/exp private/logs results/site_transfer
sha256sum -c private/logs/hash
git clone https://github.com/unica-visual-intelligence-lab/QG-MIL.git private/qg
git -C private/qg checkout --detach 5f4dbe93b65b949da69ecaf49a7a569878ace5eb
python -m site_transfer.test
python -m site_transfer.policy
python -m site_transfer.geometry
bash site_transfer/launch.sh inner main
bash site_transfer/launch.sh inner qg
bash site_transfer/launch.sh inner risk
tmux new-session -d -s st_all 'bash site_transfer/all.sh >private/logs/all 2>&1'
tmux new-session -d -s st_replay 'bash site_transfer/replay.sh >private/logs/replays 2>&1'
```

The original run started the risk iteration during the first inner sweep, using queue.sh and risk_queue.sh as separate dispatchers. all.sh provides the same dependency order in one script for a fresh run. Do not run both dispatch options. The launch arguments are main, qg and risk. qg_control.py trains the external model using its own classification logit. Model weights and input features stay private. Each fit writes its own atomic cache with a training signature. The split check requires the source and outer hospitals to be distinct. The outer stage requires the relevant source locks. The two dispatchers have independent log files for error inspection.

Monitor private/logs/st_*.log, the dispatch log and the replay logs. If interrupted, use the individual stage and kind in launch.sh after the corresponding workers have exited. Never reuse success flags with changed definitions. When training, statistical analysis and graph interventions are complete, verify and plot.

```bash
python -m site_transfer.calibration
CUDA_VISIBLE_DEVICES=1 python -m site_transfer.refit
bash site_transfer/backbone.sh
python -m site_transfer.verify
python -m site_transfer.figures
```

See plan.md, second.md and followup.md for the staged choices. See results/site_transfer for aggregate tables and scientific interpretation. The inputs were already used extensively in earlier rounds, so these are exploratory studies. The observed AUROC limit in the inner selector is a tuning constraint, distinct from an outer noninferiority confidence bound.
