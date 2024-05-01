#!/usr/bin/bash

python=/home/local/eda13/gc29434/miniconda3/envs/dopc/bin/python

# data_idx=3
scales=(0.1 0.2 0.3 0.4 0.5 0.6 0.7 0.8 0.9 1)
segs=(20 40 60 80 100)

for scale in "${scales[@]}"; do
    for seg in "${segs[@]}"; do
        exp_name="seg$seg""_s$scale"
        echo $exp_name
        $python src/diffopc.py opc.SEG_LENGTH=$seg opc.corner_vel_scale=$scale extras.print_config=false logger.aim.experiment=$exp_name logger.aim.repo=aim-meef-vis
    done
done
