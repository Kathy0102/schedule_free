#!/bin/bash

# This script automates running experiments for different weight decay strategies
# in the AdamWScheduleFreeVariants optimizer.

set -e

# --- Configuration ---
# Activate your Python environment (e.g., conda or venv)
# Example for conda:
# source /path/to/your/conda/etc/profile.d/conda.sh
# conda activate your_env_name

LOG_DIR_BASE="mnist_logs"
EPOCHS=14
BATCH_SIZE=64
LEARNING_RATE=0.0025
WEIGHT_DECAY=0.01

# Optional LSF (bsub) settings
# Set LSF_SUBMIT=1 to submit jobs to LSF; otherwise runs locally.
LSF_SUBMIT=${LSF_SUBMIT:-0}
LSF_QUEUE=${LSF_QUEUE:-gpu}
LSF_GPU=${LSF_GPU:-"num=1"}
LSF_CORES=${LSF_CORES:-2}
JOB_PREFIX=${JOB_PREFIX:-"sf_mnist_wd"}
FORCE_CPU=${FORCE_CPU:-0}

# Array of decay strategies to test
DECAY_TYPES=("y" "x" "z" "ema_z")
# Array of random seeds for reproducibility
SEEDS=(1 2 3)

# Get the directory of the script
SCRIPT_DIR=$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" &> /dev/null && pwd)
cd "$SCRIPT_DIR"

mkdir -p "$LOG_DIR_BASE"
mkdir -p "$LOG_DIR_BASE/lsf_logs"
echo "Running experiments, logs will be saved in $(pwd)/${LOG_DIR_BASE}"

# Clean up previous results summary
rm -f "${LOG_DIR_BASE}/results.csv"

for decay_type in "${DECAY_TYPES[@]}"
do
  for seed in "${SEEDS[@]}"
  do
    echo "==> Running experiment: decay_on=${decay_type}, seed=${seed}"

    EXTRA_FLAGS=""
    if [ "$FORCE_CPU" -eq 1 ]; then
      EXTRA_FLAGS="--no-cuda"
    fi

    if [ "$LSF_SUBMIT" -eq 1 ]; then
      JOB_NAME="${JOB_PREFIX}_${decay_type}_seed${seed}"
      OUT_FILE="${LOG_DIR_BASE}/lsf_logs/%J_${JOB_NAME}_out"
      ERR_FILE="${LOG_DIR_BASE}/lsf_logs/%J_${JOB_NAME}_err"

      bsub -J "${JOB_NAME}" \
        -gpu "${LSF_GPU}" \
        -n ${LSF_CORES} \
        -o "${OUT_FILE}" \
        -e "${ERR_FILE}" \
        -q "${LSF_QUEUE}" \
        "CUDA_VISIBLE_DEVICES=0 python main.py \
          --epochs ${EPOCHS} \
          --batch-size ${BATCH_SIZE} \
          --lr ${LEARNING_RATE} \
          --weight-decay ${WEIGHT_DECAY} \
          --decay_on ${decay_type} \
          --seed ${seed} \
          --log_dir ${LOG_DIR_BASE} \
          --save-model ${EXTRA_FLAGS}"
    else
      # Local run (CPU/GPU)
      CUDA_VISIBLE_DEVICES=0 python main.py \
        --epochs ${EPOCHS} \
        --batch-size ${BATCH_SIZE} \
        --lr ${LEARNING_RATE} \
        --weight-decay ${WEIGHT_DECAY} \
        --decay_on ${decay_type} \
        --seed ${seed} \
        --log_dir ${LOG_DIR_BASE} \
        --save-model ${EXTRA_FLAGS}
    fi

    echo "==> Finished experiment: decay_on=${decay_type}, seed=${seed}"
    echo "-----------------------------------------------------"
  done
done

echo "All experiments finished."
echo "Final results summary saved in ${LOG_DIR_BASE}/results.csv"
if [ "$LSF_SUBMIT" -eq 0 ]; then
  python plot_results.py --log-dir ${LOG_DIR_BASE}
fi
echo "To visualize results, run: tensorboard --logdir ${LOG_DIR_BASE}"
