#!/usr/bin/env bash
set -e
umask 077
cd "$(dirname "$0")/.."
source private/env
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 CUDA_VISIBLE_DEVICES="$1"
mkdir -p private/reference_v1
exec python -u -m "reference_study.$2" "${@:3}"
