#!/bin/bash
#SBATCH --job-name=multi_rnn_training
#SBATCH --output=logs/output_%A_%a.out
#SBATCH --error=logs/error_%A_%a.err
#SBATCH --array=0-4
#SBATCH --time=00:30:00
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=4
#SBATCH --mem=16GB


module purge
module load python/intel/3.8.6   # Same version used to create your venv
module load cuda/11.8            # Optional, if your code uses CUDA

# Activate your virtual environment
source /scratch/jp7477/pyml/bin/activate

mkdir -p logs

# Optional: make sure Python sees the GPU assigned by SLURM
export CUDA_VISIBLE_DEVICES=$SLURM_JOB_GPUS

python my_script.py --run_id ${SLURM_ARRAY_TASK_ID}
