#!/bin/bash

# Run the training script in the background
nohup python3 -u train_and_test_other_datasets.py > other_datasets_log.txt 2>&1 &

# Print the PID of the training script
echo "Training script PID: $!"