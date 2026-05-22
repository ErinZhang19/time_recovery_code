#!/bin/bash
#SBATCH --job-name=time_delay_cpu
#SBATCH --output=logs/out_%A_%a.log
#SBATCH --error=logs/err_%A_%a.log
#SBATCH --array=0-5        # 40 runs, max 6 in parallel (tune this)
#SBATCH --time=00:40:00       # set close to your real runtime
#SBATCH --cpus-per-task=4     # CPU threads per task
#SBATCH --mem=128GB             # right-size this if possible

module purge
source /scratch/$USER/pyml/bin/activate
export OMP_NUM_THREADS=$SLURM_CPUS_PER_TASK
# optional: keep Python/BLAS from oversubscribing cores

mkdir -p logs
cd ..
python main-multi.py 
