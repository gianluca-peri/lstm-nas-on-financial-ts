#!/bin/bash

# Run the training script in the background
nohup python3 -u train.py > train_log.txt 2>&1 &

# Print the PID of the training script
echo "Training script PID: $!"