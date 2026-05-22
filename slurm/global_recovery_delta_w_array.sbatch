#!/bin/bash
#SBATCH --job-name=global_delta_w
#SBATCH --account=torch_pr_468_general
#SBATCH --time=08:00:00
#SBATCH --cpus-per-task=2
#SBATCH --mem=16G
#SBATCH --array=0-39
#SBATCH --output=/scratch/jt4994/time_recovery/rnns/global_recovery_delta_w_batch5_mode_lr/logs/%x_%A_%a.out
#SBATCH --error=/scratch/jt4994/time_recovery/rnns/global_recovery_delta_w_batch5_mode_lr/logs/%x_%A_%a.err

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
mkdir -p /scratch/jt4994/time_recovery/rnns/global_recovery_delta_w_batch5_mode_lr/logs

OUTPUT_DIR="${OUTPUT_DIR:-/scratch/jt4994/time_recovery/rnns/global_recovery_delta_w_batch5_mode_lr}"
SELECTION_CSV="${SELECTION_CSV:-/scratch/jt4994/time_recovery/codes/recovery_baseline_selection.csv}"
STEPS="${STEPS:-1500}"
SAVE_EVERY="${SAVE_EVERY:-100}"
MAX_BASELINES="${MAX_BASELINES:-10}"
MODE_KEYS_CSV="${MODE_KEYS_CSV:-1a_lip_internal,1b_lip_pfc_pathway,2a_bilateral_lip,2b_distributed}"
LR_BY_MODE="${LR_BY_MODE:-1a_lip_internal:5e-5,1b_lip_pfc_pathway:1.05e-4,2a_bilateral_lip:3.20e-5,2b_distributed:2.40e-5}"
MODE="${MODE:-train}"

if [[ "${MODE}" == "plot" ]]; then
    echo "[MODE] plot only"
    python global_recovery_delta_w_analysis.py \
        --analysis-only \
        --selection-csv "${SELECTION_CSV}" \
        --output-dir "${OUTPUT_DIR}" \
        --batch-sizes 5 \
        --mode-keys "${MODE_KEYS_CSV}" \
        --max-baselines "${MAX_BASELINES}" \
        --lr-by-mode "${LR_BY_MODE}" \
        --stepwise
    exit 0
fi

MODE_KEYS=(1a_lip_internal 1b_lip_pfc_pathway 2a_bilateral_lip 2b_distributed)
TASK_ID="${SLURM_ARRAY_TASK_ID}"
MODE_INDEX=$(( TASK_ID / MAX_BASELINES ))
BASELINE_INDEX=$(( TASK_ID % MAX_BASELINES ))

if (( MODE_INDEX < 0 || MODE_INDEX >= ${#MODE_KEYS[@]} )); then
    echo "[ERROR] Invalid task id ${TASK_ID}; expected 0-$(( ${#MODE_KEYS[@]} * MAX_BASELINES - 1 ))"
    exit 1
fi

MODE_KEY="${MODE_KEYS[${MODE_INDEX}]}"

echo "[MODE] train"
echo "[TASK] task_id=${TASK_ID} batch_size=5 mode=${MODE_KEY} baseline_index=${BASELINE_INDEX}"
echo "[CONFIG] steps=${STEPS} save_every=${SAVE_EVERY} lr_by_mode=${LR_BY_MODE}"
echo "[CONFIG] selection_csv=${SELECTION_CSV}"
echo "[CONFIG] output_dir=${OUTPUT_DIR}"

python global_recovery_delta_w_analysis.py \
    --selection-csv "${SELECTION_CSV}" \
    --output-dir "${OUTPUT_DIR}" \
    --steps "${STEPS}" \
    --save-every "${SAVE_EVERY}" \
    --max-baselines "${MAX_BASELINES}" \
    --baseline-index "${BASELINE_INDEX}" \
    --batch-sizes 5 \
    --mode-keys "${MODE_KEY}" \
    --lr-by-mode "${LR_BY_MODE}" \
    --skip-plot
