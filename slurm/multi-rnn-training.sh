#!/usr/bin/env bash
set -e  # stop if any run errors

# limit math libs to 1 thread per process for speed
export OMP_NUM_THREADS=1
export OPENBLAS_NUM_THREADS=1
export MKL_NUM_THREADS=1
export VECLIB_MAXIMUM_THREADS=1

mkdir -p logs

# how many jobs to run in parallel
MAX_JOBS=8

for seed in 0 1 2 3 4; do
    echo "=== Training seed $seed ==="
    python ../main-multi.py --seed "$seed" > logs/seed_${seed}.txt 2>&1 &
    
    # if MAX_JOBS are running, wait for one to finish
    if (( $(jobs -r | wc -l) >= MAX_JOBS )); then
        wait -n
    fi
done

# wait for all remaining jobs
wait

echo "All training runs finished."