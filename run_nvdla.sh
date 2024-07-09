# python=/home/scratch.guojinc_sw/miniconda3/envs/gym/bin/python
gpu_id=$1

python=/home/local/eda13/gc29434/miniconda3/envs/dopc/bin/python


segs_all=(40 60 80 100 120 140 160 180 200 220 240 260)

# Initialize segments variable
segs=()

# Assign segments based on GPU ID
if [ "$gpu_id" -eq 0 ]; then
    segs=("${segs_all[@]:0:3}")  # Assign the first two segments
elif [ "$gpu_id" -eq 1 ]; then
    segs=("${segs_all[@]:3:3}")  # Assign the next two segments
elif [ "$gpu_id" -eq 2 ]; then
    segs=("${segs_all[@]:6:3}")  # Assign the next two segments
elif [ "$gpu_id" -eq 3 ]; then
    segs=("${segs_all[@]:9:3}")  # Assign the next two segments
else
    echo "Invalid GPU ID"
    exit 1
fi

# $python src/diffopc.py exps=nvdla

echo "Assigned segments: ${segs[@]}"

for seg in "${segs[@]}"; do
    exp_name="nvdla_seg$seg"
    echo "Running segment $seg"
    $python src/diffopc.py exps=nvdla solver.device_id=$gpu_id opc.SEG_LENGTH=$seg logger.aim.experiment=$exp_name
done