#!/bin/bash
#SBATCH --job-name=exp14v2
#SBATCH --account=proj_1910
#SBATCH --partition=rocky
#SBATCH --constraint=type_a|type_b|type_c
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=4
#SBATCH --gpus=1
#SBATCH --array=0-23%4
#SBATCH --time=06:00:00
#SBATCH --output=exp14v2-%A_%a.log

set -euo pipefail
cd "${SLURM_SUBMIT_DIR:?Submit from the repository root with sbatch}"

canon=${1:?Pass the preprocessed directory}
out=${2:?Pass a separate output directory for this series}
index=${SLURM_ARRAY_TASK_ID:?Submit this script as a job array}
threads=${SLURM_CPUS_PER_TASK:?Submit with --cpus-per-task}
if (( index < 0 || index >= 24 )); then
    printf 'Array index outside 0-23: %s\n' "$index" >&2
    exit 2
fi

export CUBLAS_WORKSPACE_CONFIG=:4096:8
export OMP_NUM_THREADS="$threads"
export MKL_NUM_THREADS="$threads"

# 4 conditions per fold: index % 4 picks the condition, index / 4 picks the fold.
conditions=(individual_grl0 individual_grl0p1 shared_only_grl0 shared_only_grl0p1)
task="${conditions[index % 4]}_f$((index / 4))_s42"
protocol=experiments/exp14_subject_adversary/protocol_v2.json
runner=code/scripts/exp10_shared_matrix/run_experiment.py
args=(--protocol "$protocol" --task "$task" --canon "$canon" --out "$out" --threads "$threads")
printf 'task=%s canon=%s out=%s node=%s\n' "$task" "$canon" "$out" "$(hostname)"
nvidia-smi --query-gpu=name,memory.total --format=csv,noheader
time .venv/bin/python -u "$runner" train "${args[@]}"
time .venv/bin/python -u "$runner" eval "${args[@]}"
