set -eu
export CUDA_VISIBLE_DEVICES=1
until ! tmux has-session -t =jaudit 2>/dev/null;do sleep 5;done
python -u -m jacobian_subspace.subspace
python -m jacobian_subspace.run_final
python -m jacobian_subspace.theory_tests
for n in 1 2;do
 python -u -m jacobian_subspace.matched_regularizers "$n"
 if [[ $n == 1 ]];then python -m jacobian_subspace.run_final 90;else python -m jacobian_subspace.run_final 135;fi
done
touch private/logs/trained
