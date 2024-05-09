#!/usr/bin/bash

python=/home/local/eda13/gc29434/miniconda3/envs/dopc/bin/python

device_id=0
data_idx=8


$python src/diffopc.py solver.device_id=$device_id opc=debug  data=single data.data_idx=$data_idx extras.print_config=false logger.aim.experiment=debug