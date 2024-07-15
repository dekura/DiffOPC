#!/bin/bash

# Set the path to the Python environment
python=/home/local/eda13/gc29434/miniconda3/envs/dopc/bin/python


y_classes=(3 5 7 9)
# y_classes=(3)


for y_class in "${y_classes[@]}"; do
    y_cond=$y_class"yeqkd"
    echo "Using y_cond: $y_cond"
    $python src/llm_opc.py exps=nvdla llm.y_cond=$y_cond logger.aim.repo=./aim_nvdla logger.aim.experiment=$y_cond
done