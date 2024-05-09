#!/usr/bin/bash

python=/home/local/eda13/gc29434/miniconda3/envs/dopc/bin/python

# data_idx=3
device_id=0

$python src/diffopc.py solver.device_id=$device_id logger.aim.experiment=debug extras.print_config=false
