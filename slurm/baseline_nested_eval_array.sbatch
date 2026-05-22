#!/bin/bash
#SBATCH --job-name=baseline_nested
#SBATCH --account=torch_pr_468_general
#SBATCH --time=04:00:00
#SBATCH --cpus-per-task=2
#SBATCH --mem=12G
#SBATCH --array=0-99
#SBATCH --output=/scratch/jt4994/time_recovery/rnns/baseline_nested/logs/%x_%A_%a.out
#SBATCH --error=/scratch/jt4994/time_recovery/rnns/baseline_nested/logs/%x_%A_%a.err

source ~/.bashrc
set -euo pipefail

ENV_NAME="${ENV_NAME:-torchclean}"
if conda env list | awk '{print $1}' | grep -qx "${ENV_NAME}"; then
    conda activate "${ENV_NAME}"
else
    echo "[ERROR] conda env '${ENV_NAME}' not found."
    conda info --envs || true
    exit 1
fi

cd /scratch/jt4994/time_recovery/codes

BASE_DIR=/scratch/jt4994/time_recovery/rnns/baseline_nested
LOG_DIR="${BASE_DIR}/logs"
NUM_TRIALS="${NUM_TRIALS:-2000}"
TASK_ID="${SLURM_ARRAY_TASK_ID}"
SEED_LIST="${SEED_LIST:-0,2,3,4,5,6,7,8,9,10}"
IFS=',' read -r -a SEEDS <<< "${SEED_LIST}"
N_SEEDS="${#SEEDS[@]}"
MAX_TASK_ID=$((N_SEEDS * 10 - 1))
if [ "${TASK_ID}" -gt "${MAX_TASK_ID}" ]; then
    echo "[SKIP] task ${TASK_ID} exceeds max task id ${MAX_TASK_ID} for SEED_LIST=${SEED_LIST}"
    exit 0
fi
SEED="${SEEDS[$((TASK_ID / 10))]}"
REPEAT_ID="$((TASK_ID % 10))"
OUT_DIR="${OUT_DIR:-${BASE_DIR}/seed_${SEED}_job_${SLURM_ARRAY_JOB_ID}}"

mkdir -p "${LOG_DIR}" "${OUT_DIR}"

python /scratch/jt4994/time_recovery/codes/eval_psychometric_nested_baseline.py \
  --seed "${SEED}" \
  --repeat-id "${REPEAT_ID}" \
  --num-trials "${NUM_TRIALS}" \
  --ckpt-dir "/scratch/jt4994/time_recovery/rnns" \
  --output-dir "${OUT_DIR}"

echo "DONE seed=${SEED} repeat=${REPEAT_ID} output=${OUT_DIR}"
