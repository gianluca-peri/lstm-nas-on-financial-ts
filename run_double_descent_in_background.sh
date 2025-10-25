#!/bin/bash

# Run the training script in the background
nohup python3 -u double_descent.py > double_descent_log.txt 2>&1 &

# Print the PID of the script
echo "Script PID: $!"