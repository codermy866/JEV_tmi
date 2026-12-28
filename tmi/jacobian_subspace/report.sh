set -eu
export CUDA_VISIBLE_DEVICES=1
for module in verify_initial evaluate certificates statistics diagnostics intervention check figures; do
    python -u -m "jacobian_subspace.${module}"
done
