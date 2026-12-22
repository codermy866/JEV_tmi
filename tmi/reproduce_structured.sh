#!/bin/bash
# Run from a new tmi worktree with authorized archives, not in a published results directory.
set -euo pipefail
umask 077
: "${JEV_DATA_ROOT:?}" "${JEV_PHYSICAL_CACHE:?}" "${JEV_VIEW_CACHE:?}" "${JEV_TOKEN_CACHE:?}" "${JEV_OCT_BASE:?}"
mkdir -p private/lit
exec 9>private/structured.lock
flock -n 9
exec >>"private/job_$(date +%Y%m%d_%H%M%S).log" 2>&1
echo "$(hostname) $(date)"
# Redirect outputs to an isolated tree; symlink only the base scripts required by study.
root=$PWD
mkdir -p private/reproduction/tmi
for f in "$root"/*.py;do ln -sfn "$f" "private/reproduction/tmi/$(basename "$f")";done
ln -sfn "$root/../benchmark.py" private/reproduction/benchmark.py
cd private/reproduction/tmi
mkdir -p private/lit
if [[ ! -d private/lit/MAMMOTH ]];then git clone -q https://github.com/mahmoodlab/MAMMOTH.git private/lit/MAMMOTH;fi
git -C private/lit/MAMMOTH checkout -q aeeaffcd12500ed8dddec67665a33eb129c9ed84
sha256sum structured_*.py >private/source.new
if [[ -f private/source.lock ]];then cmp private/source.lock private/source.new;else cp private/source.new private/source.lock;fi
python structured_check.py
if [[ ! -f private_colpo.npy ]];then python audit_local.py;fi
python predictive_audit.py
bash "$root/structured_monitor.sh" "$$" &
bash "$root/structured_stages.sh"
