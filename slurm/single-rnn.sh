#!/bin/bash

TRAIN_SCRIPT="/Users/stanleypark/Desktop/compensation-multiRNN/main-single.py"

# List of i values (change as needed)
for i in 0 1 2 3
do
    echo "Launching training with i=$i"
    python3 "$TRAIN_SCRIPT" "$i" > logs/train_$i.log 2>&1 &
done

# Wait for all jobs to finish
wait
echo "All training jobs finished."