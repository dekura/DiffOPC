#!/bin/bash

# python=/home/scratch.guojinc_sw/miniconda3/envs/gym/bin/python
python=/home/local/eda13/gc29434/miniconda3/envs/dopc/bin/python

# data_idx=3
device_id=0

data_idxs=(1 2 3 4 5 6 7 8 9 10)

for data_idx in ${data_idxs[@]}; do
    $python src/rlopc.py solver.device_id=$device_id data.data_idx=$data_idx
done
