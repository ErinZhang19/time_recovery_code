#!/bin/bash
#SBATCH --job-name=no_inact_tail
#SBATCH --account=torch_pr_468_general
#SBATCH --time=08:00:00
#SBATCH --cpus-per-task=2
#SBATCH --mem=16G
#SBATCH --array=0-2
#SBATCH --output=/scratch/jt4994/time_recovery/rnns/no_inactivation_tail_eval/logs/%x_%A_%a.out
#SBATCH --error=/scratch/jt4994/time_recovery/rnns/no_inactivation_tail_eval/logs/%x_%A_%a.err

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

BASE_DIR=/scratch/jt4994/time_recovery/rnns/no_inactivation_tail_eval
LOG_DIR="${BASE_DIR}/logs"
SEEDS=(0 1 2)
SEED="${SEEDS[$SLURM_ARRAY_TASK_ID]}"
STEPS="${STEPS:-10000}"
BATCH_SIZE="${BATCH_SIZE:-100}"
LR="${LR:-0.001}"
TAIL_SPAN="${TAIL_SPAN:-500}"
EVAL_EVERY="${EVAL_EVERY:-50}"
NUM_TRIALS="${NUM_TRIALS:-2000}"
OUT_DIR="${OUT_DIR:-${BASE_DIR}/seed_${SEED}_job_${SLURM_ARRAY_JOB_ID}}"

mkdir -p "${LOG_DIR}" "${OUT_DIR}"

python /scratch/jt4994/time_recovery/codes/train_no_inactivation_tail_eval.py \
  --seed "${SEED}" \
  --steps "${STEPS}" \
  --batch-size "${BATCH_SIZE}" \
  --lr "${LR}" \
  --tail-span "${TAIL_SPAN}" \
  --eval-every "${EVAL_EVERY}" \
  --num-trials "${NUM_TRIALS}" \
  --output-dir "${OUT_DIR}"

echo "DONE seed=${SEED} output=${OUT_DIR}"
