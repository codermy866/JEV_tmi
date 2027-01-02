#!/usr/bin/env bash
# Run after launching workers and image jobs. Safe to resume.
set -eu
cd "$(dirname "$0")/.."
umask 077
p=private/reference_v1
exec 8>"$p/finish.lock"
flock -n 8
wait_for() {
    until test -f "$p/$1.ok"; do
        if ! tmux has-session -t "=$2" 2>/dev/null; then
            test -f "$p/$1.ok" && break
            echo "Missing checkpoint $1, check $2 logs" >&2
            exit 1
        fi
        sleep 5
    done
}
task() {
    local marker=$1
    shift
    if ! test -f "$p/$marker.ok"; then
        bash reference_study/start.sh "$@"
        touch "$p/$marker.ok"
    fi
}
for i in 0 1; do wait_for "worker$i" "jev_ref_$i"; done
task source 0 report source
task transfer 1 evaluate transfer
task external 0 report external
wait_for pixels ref_pixels
wait_for encode ref_encode40
task paired 1 evaluate paired
task mechanism 0 mechanism
echo "All sections complete"
