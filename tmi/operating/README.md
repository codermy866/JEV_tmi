# Operating-point validation

Run from a dedicated tmi worktree based on 38cc067. This directory contains task-specific code and the analysis plans. The primary plans were recorded before their respective training stages. Historical scores and some earlier stage results were known. This study is retrospective.

## Setup

Use an authorized checkout with private/env and private/start from the Jacobian worktree. Provide the same read-only data roots, private_colpo.npy, private/projectedA.npy, private/dinov2B.npy, private/visionfmB.npy, private/logs/hash and the existing private/history, private/osl, private/center, private/ds and private/j caches. Existing caches are read-only inputs. Supply a fresh private/runs and private/cross for the new fits. Keep the historical results from the base commit. The two GPU jobs use device IDs 0 and 1 and named tmux sessions. This code does not release data or credentials.

For a fresh run with both GPUs available, launch from tmi as follows. Keep the same Python environment and paths for tmux. Each worker loads private/env before selecting its GPU.

```bash
source private/env
mkdir -p private/logs private/runs private/cross results/operating
python -m operating.test
bash operating/launch.sh base
tmux new-session -d -s op_queue 'bash operating/queue.sh >private/logs/queue.log 2>&1'
tmux new-session -d -s op_report 'bash operating/report.sh >private/logs/report 2>&1'
tmux new-session -d -s op_finish 'bash operating/finish.sh >private/logs/finish 2>&1'
bash operating/cross.sh
```

Follow private/logs/base{0,1}.log, extend{0,1}.log, cross{0,1}.log, report and finish. For limited GPU memory, start cross.sh only after finish.sh has completed. Sessions write .ok files on successful completion. Resume an interrupted training stage with the same code and inputs after the corresponding workers exit. The runners check signatures before reusing model responses. The shell scripts wait for stage success flags, so inspect the corresponding log if a flag is missing. The main report ends with decompose, the second report ends with threshold_uncertainty.

After training and both reports are complete, run the following.

```bash
python -m operating.cross_stats
python -m operating.cross_uncertainty
python -m operating.calibration_check
python -m operating.verify
python -m operating.figures
```

## Outputs

The aggregate tables are in results/operating. R0 denotes ABMIL, R4 denotes FullVar 0.1, R10 denotes uniform pooling with within-site variance, R3m denotes global Jacobian regularization matched on the first three batches. Half uses half the pooled value as reference. Weighted uses the historical similarity-weighted adjacent replacement cost. Oblique is the additional patient mean projection. Algorithms and controls are explained in method.md in the results directory.

summary.csv and centers.csv contain both zero-logit sensitivity/specificity and source-90 se/sp. stableFN uses source-90 and is normalized over positives. masks.csv freezes the complete-input scores, while remask.csv recomputes the patient mean. H is the patient mean of the positive part of the NLL change. The additional high-sensitivity ROC table averages specificity over a range of sensitivities and cannot be used as a deployment threshold. Bootstrap intervals condition on the trained models. Test-center predictions never enter the threshold or projection fits.

Zero values in the primary manifest's replay field are placeholders for inner folds and new methods that lack a historical model. Historical logit verification applies only to six original outer arms and the ABMIL and FullVar external backbone controls. The cross-backbone manifest uses the training timers recorded by the inherited OSL runner, while primary timers also include evaluation work. Runtimes include concurrent execution, so they are descriptive and should not be treated as a controlled latency benchmark.

The source fit checks and generated files are aggregate-only. Raw per-patient model outputs, clinical inputs, local feature caches and their paths must stay private. The probability follow-up in calibration_check.py is exploratory and was added after the main results were observed.
