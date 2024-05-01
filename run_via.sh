#!/usr/bin/bash

python=/home/local/eda13/gc29434/miniconda3/envs/dopc/bin/python

# data_idx=3
device_id=0

steps=(1 2)
iters=(30 50 70)

exp_name="seg20"
for iter in "${iters[@]}"; do
    sraf_iter=$((iter + 20))
    for step in "${steps[@]}"; do
        $python src/diffopc.py solver.device_id=$device_id opc.SEG_LENGTH=20 opc.Iterations=$iter opc.IsInsertSRAF=False opc.StepSize=$step logger.aim.experiment=$exp_name logger.aim.repo=aim-via
    done
done

exp_name="seg20_sraf"
for iter in "${iters[@]}"; do
    sraf_iter=$((iter + 20))
    for step in "${steps[@]}"; do
        $python src/diffopc.py solver.device_id=$device_id opc.SEG_LENGTH=20 opc.Iterations=$iter opc.SRAF_ITERATIONS=$sraf_iter opc.StepSize=$step logger.aim.experiment=$exp_name logger.aim.repo=aim-via
    done
done


exp_name="seg40"
for iter in "${iters[@]}"; do
    sraf_iter=$((iter + 20))
    for step in "${steps[@]}"; do
        $python src/diffopc.py solver.device_id=$device_id opc.SEG_LENGTH=40 opc.Iterations=$iter opc.IsInsertSRAF=False opc.StepSize=$step logger.aim.experiment=$exp_name logger.aim.repo=aim-via
    done
done

exp_name="seg40_sraf"
for iter in "${iters[@]}"; do
    sraf_iter=$((iter + 20))
    for step in "${steps[@]}"; do
        $python src/diffopc.py solver.device_id=$device_id opc.SEG_LENGTH=40 opc.Iterations=$iter opc.SRAF_ITERATIONS=$sraf_iter opc.StepSize=$step logger.aim.experiment=$exp_name logger.aim.repo=aim-via
    done
done



# Exp 1
exp_name="seg60"
for iter in "${iters[@]}"; do
    sraf_iter=$((iter + 20))
    for step in "${steps[@]}"; do
        $python src/diffopc.py solver.device_id=$device_id opc.SEG_LENGTH=60 opc.Iterations=$iter opc.IsInsertSRAF=False opc.StepSize=$step logger.aim.experiment=$exp_name logger.aim.repo=aim-via
    done
done

exp_name="seg60_sraf"
for iter in "${iters[@]}"; do
    sraf_iter=$((iter + 20))
    for step in "${steps[@]}"; do
        $python src/diffopc.py solver.device_id=$device_id opc.SEG_LENGTH=60 opc.Iterations=$iter opc.SRAF_ITERATIONS=$sraf_iter opc.StepSize=$step logger.aim.experiment=$exp_name logger.aim.repo=aim-via
    done
done
