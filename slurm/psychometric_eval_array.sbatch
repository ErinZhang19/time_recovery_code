#!/bin/bash
#SBATCH --job-name=psy_eval
#SBATCH --account=torch_pr_468_general
#SBATCH --time=04:00:00
#SBATCH --cpus-per-task=2
#SBATCH --mem=12G
#SBATCH --array=0-9
#SBATCH --output=/scratch/jt4994/rnns/psychometric_eval/logs/%x_%A_%a.out
#SBATCH --error=/scratch/jt4994/rnns/psychometric_eval/logs/%x_%A_%a.err

source ~/.bashrc
set -eo pipefail
conda activate torchclean

cd /scratch/jt4994/codes
mkdir -p /scratch/jt4994/rnns/psychometric_eval/logs

SEEDS=(0 2 3 4 5 6 7 8 9 10)
SEED=${SEEDS[$SLURM_ARRAY_TASK_ID]}
OUT_DIR="/scratch/jt4994/rnns/psychometric_eval/job_${SLURM_ARRAY_JOB_ID}"
mkdir -p "$OUT_DIR"

python /scratch/jt4994/codes/eval_psychometric_inactivation.py \
  --seed "$SEED" \
  --inacts "0,6,12" \
  --num_trials 2000 \
  --ckpt_dir "/scratch/jt4994/rnns" \
  --output_dir "$OUT_DIR"

echo "DONE seed=$SEED output=$OUT_DIR"

