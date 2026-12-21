# JEV_tmi

Research code for patient-level cervical OCT classification with repeated observations. The latest study compares exact replacement consistency, sensitivity variance, attention and instance-score controls. The visual backbone is frozen. GPU training updates a projection and MIL head on cached 5120-dimensional frame embeddings.

## Environment

Use Python 3.10, CUDA-enabled PyTorch and two visible GPUs. Install requirements.txt. Set JEV_DATA_ROOT to the authorized experiment archive containing stages 196–209. The private cohort, frame index and embeddings, fold projections, clinical caches, image files and model weights are excluded. Absolute paths inside archive manifests must resolve locally. For preview image paths only, JEV_OLD_PREFIX and JEV_NEW_PREFIX optionally remap a directory prefix.

## Experiments

From tmi, run the following with the authorized inputs. Existing private predictions are reused, so use a clean working directory when changing settings.

```bash
bash reproduce.sh
mkdir -p preview compact
python preview_teacher.py
bash gpu/run.sh
python gpu_eval.py
bash swap/run.sh
python swap_eval.py
```

The GPU scripts use five leave-one-center-out folds, three seeds and 36, 48, 72 or 120 frames per patient. The swap evaluation also reads the earlier GPU predictions. It writes summary, centers, paired and detail CSV files under tmi/swap. Comparisons are exploratory. The replacement identity can be checked with NumPy alone using python tmi/swap/check.py from the repository root.

Additional scripts cover baseline selection, finite-population sampling, sequential calibration and low-resolution preview studies. Run preview_run.sh before the compact experiments. Keep generated data private.
