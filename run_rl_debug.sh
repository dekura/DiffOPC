#!/bin/bash

python=/home/scratch.guojinc_sw/miniconda3/envs/gym/bin/python

data_idx=8
device_id=0


$python src/rlopc.py solver.device_id=$device_id  data.data_idx=$data_idx
