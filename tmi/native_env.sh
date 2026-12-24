set -eu
umask 077
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1
mkdir -p private results/native
