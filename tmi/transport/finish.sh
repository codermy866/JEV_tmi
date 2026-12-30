#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")/.."
source private/env
umask 077
export CUDA_VISIBLE_DEVICES=1
r=private/transport_v1
await_stage() {
    local marker="$1"
    shift
    while ! test -e "$r/$marker.ok"; do
        local active=0
        for session in "$@"; do
            if tmux has-session -t "=$session" 2>/dev/null; then active=1; fi
        done
        if [[ "$active" == 0 ]] && ! test -e "$r/$marker.ok"; then
            echo "missing $marker.ok"
            exit 1
        fi
        sleep 5
    done
}
await_stage fit0 jev_fit0
await_stage fit1 jev_fit1
if [[ ! -e "$r/internal_report.ok" ]]; then
    python -u -m transport.predict source
    python -u -m transport.report internal
fi
await_stage pixels jev_pages
await_stage hash jev_hash
while [[ $(find "$r/features" -maxdepth 1 -type f -name '[0-9]*.npz' ! -name '*.tmp.npz' | wc -l) -lt 972 ]]; do
    if ! tmux has-session -t '=jev_encode_0' 2>/dev/null && ! tmux has-session -t '=jev_encode_1' 2>/dev/null; then
        echo 'incomplete external feature cache'
        exit 1
    fi
    sleep 5
done
python -u -m transport.audit target
python -u -m transport.predict external
python -u -m transport.report external
date
