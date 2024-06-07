#!/bin/bash

# Get command line arguments
sid=$1
gpu_id=$2

# Check if the start index (sid) is provided
if [ -z "$sid" ]; then
    echo "Usage: $0 <start_idx> <gpu_id>"
    exit 1
fi

# Check if the GPU ID is provided
if [ -z "$gpu_id" ]; then
    echo "Please specify a GPU ID."
    exit 1
fi

# Set the path to the Python environment
python=/home/local/eda13/gc29434/miniconda3/envs/dopc/bin/python

# Calculate end_idx
end_idx=$(($sid + 1))

# Print the GPU device, start_idx, and end_idx being used
echo "NVDLA Device: $gpu_id Using start_idx: $sid, end_idx: $end_idx"

# Change the EPE check interval to 80
# Run the Python script with parameters
$python src/rlopc.py exps=nvdla rl=default solver.device_id=$gpu_id data.start_idx=$sid data.end_idx=$end_idx
