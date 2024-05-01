#!/usr/bin/bash

python=/home/local/eda13/gc29434/miniconda3/envs/dopc/bin/python

# data_idx=3

$python src/diffopc.py solver.device_id=1 logger.aim.experiment=debug
