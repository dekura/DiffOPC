#!/usr/bin/bash

python=/home/scratch.guojinc_sw/miniconda3/envs/gym/bin/python

# data_idx=3

$python src/diffopc.py opc.SEG_LENGTH=80 logger.aim.experiment=debug
