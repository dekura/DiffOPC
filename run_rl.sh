#!/usr/bin/bash

python=/home/local/eda13/gc29434/miniconda3/envs/dopc/bin/python

data_idx=3
device_id=0

seg_lens=(5 10 15 20 25 30 35 40 45 50 55 60 65 70 75 80 85 90 95 100 105 110)

for seg_len in "${seg_lens[@]}"; do
    $python src/diffopc.py solver.device_id=$device_id opc=rl opc.SEG_LENGTH=$seg_len data=single data.data_idx=$data_idx logger.aim.experiment=rl_$seg_len logger.aim.repo=aim_rl
done
