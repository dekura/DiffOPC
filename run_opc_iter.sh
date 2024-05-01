#!/usr/bin/bash

python=/home/local/eda13/gc29434/miniconda3/envs/dopc/bin/python

device_id=1

steps=(2)
iters=(60 70 80 90)


exp_name="iter_seg20"
for iter in "${iters[@]}"; do
    sraf_iter=$((iter + 20))
    for step in "${steps[@]}"; do
        $python src/diffopc.py solver.device_id=$device_id opc.SEG_LENGTH=20 opc.Iterations=$iter opc.IsInsertSRAF=False opc.StepSize=$step logger.aim.experiment=$exp_name
    done
done

exp_name="iter_seg20_sraf"
for iter in "${iters[@]}"; do
    sraf_iter=$((iter + 20))
    for step in "${steps[@]}"; do
        $python src/diffopc.py solver.device_id=$device_id opc.SEG_LENGTH=20 opc.Iterations=$iter opc.SRAF_ITERATIONS=$sraf_iter opc.StepSize=$step logger.aim.experiment=$exp_name
    done
done


exp_name="iter_seg40"
for iter in "${iters[@]}"; do
    sraf_iter=$((iter + 20))
    for step in "${steps[@]}"; do
        $python src/diffopc.py solver.device_id=$device_id opc.SEG_LENGTH=40 opc.Iterations=$iter opc.IsInsertSRAF=False opc.StepSize=$step logger.aim.experiment=$exp_name
    done
done

exp_name="iter_seg40_sraf"
for iter in "${iters[@]}"; do
    sraf_iter=$((iter + 20))
    for step in "${steps[@]}"; do
        $python src/diffopc.py solver.device_id=$device_id opc.SEG_LENGTH=40 opc.Iterations=$iter opc.SRAF_ITERATIONS=$sraf_iter opc.StepSize=$step logger.aim.experiment=$exp_name
    done
done


# Exp 1
exp_name="iter_seg60"
for iter in "${iters[@]}"; do
    sraf_iter=$((iter + 20))
    for step in "${steps[@]}"; do
        $python src/diffopc.py solver.device_id=$device_id opc.SEG_LENGTH=60 opc.Iterations=$iter opc.IsInsertSRAF=False opc.StepSize=$step logger.aim.experiment=$exp_name
    done
done

exp_name="iter_seg60_sraf"
for iter in "${iters[@]}"; do
    sraf_iter=$((iter + 20))
    for step in "${steps[@]}"; do
        $python src/diffopc.py solver.device_id=$device_id opc.SEG_LENGTH=60 opc.Iterations=$iter opc.SRAF_ITERATIONS=$sraf_iter opc.StepSize=$step logger.aim.experiment=$exp_name
    done
done


# Exp 2
exp_name="iter_seg80"
for iter in "${iters[@]}"; do
    sraf_iter=$((iter + 20))
    for step in "${steps[@]}"; do
        $python src/diffopc.py solver.device_id=$device_id opc.SEG_LENGTH=80 opc.Iterations=$iter opc.IsInsertSRAF=False opc.StepSize=$step logger.aim.experiment=$exp_name
    done
done

exp_name="iter_seg80_sraf"
for iter in "${iters[@]}"; do
    sraf_iter=$((iter + 20))
    for step in "${steps[@]}"; do
        $python src/diffopc.py solver.device_id=$device_id opc.SEG_LENGTH=80 opc.Iterations=$iter opc.SRAF_ITERATIONS=$sraf_iter opc.StepSize=$step logger.aim.experiment=$exp_name
    done
done


# Exp 3
exp_name="iter_seg100"

for iter in "${iters[@]}"; do
    sraf_iter=$((iter + 20))
    for step in "${steps[@]}"; do
        $python src/diffopc.py solver.device_id=$device_id opc.SEG_LENGTH=100 opc.Iterations=$iter opc.IsInsertSRAF=False opc.StepSize=$step logger.aim.experiment=$exp_name
    done
done


exp_name="iter_seg100_sraf"
for iter in "${iters[@]}"; do
    sraf_iter=$((iter + 20))
    for step in "${steps[@]}"; do
        $python src/diffopc.py solver.device_id=$device_id opc.SEG_LENGTH=100 opc.Iterations=$iter opc.SRAF_ITERATIONS=$sraf_iter opc.StepSize=$step logger.aim.experiment=$exp_name
    done
done
