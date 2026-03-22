#!/bin/bash

# CIFAR-10/100 experiments for Schedule-Free AdamW variants.

set -e

LOG_DIR_BASE="cifar_logs"
EPOCHS=200
BATCH_SIZE=128
TEST_BATCH_SIZE=256
LEARNING_RATE=0.0025
WEIGHT_DECAY=0.0001
WARMUP_STEPS=0

# Optional LSF (bsub) settings
LSF_SUBMIT=${LSF_SUBMIT:-0}
LSF_QUEUE=${LSF_QUEUE:-gpu}
LSF_GPU=${LSF_GPU:-"num=1"}
LSF_CORES=${LSF_CORES:-2}
JOB_PREFIX=${JOB_PREFIX:-"sf_cifar_wd"}
FORCE_CPU=${FORCE_CPU:-0}

# Array of datasets, decay strategies, and seeds
DATASETS=("cifar10" "cifar100")
DECAY_TYPES=("y" "x" "z" "ema_z")
SEEDS=(1 2 3)

SCRIPT_DIR=$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" &> /dev/null && pwd)
cd "$SCRIPT_DIR"

mkdir -p "$LOG_DIR_BASE"
mkdir -p "$LOG_DIR_BASE/lsf_logs"
if [ "${RESET_RESULTS:-0}" -eq 1 ]; then
  rm -f "${LOG_DIR_BASE}/results.csv"
fi

echo "Running CIFAR experiments, logs at $(pwd)/${LOG_DIR_BASE}"

for dataset in "${DATASETS[@]}"
do
  for decay_type in "${DECAY_TYPES[@]}"
  do
    for seed in "${SEEDS[@]}"
    do
      echo "==> ${dataset} | decay_on=${decay_type} | seed=${seed}"

      EXTRA_FLAGS=""
      if [ "$FORCE_CPU" -eq 1 ]; then
        EXTRA_FLAGS="--no-cuda"
      fi

      if [ "$LSF_SUBMIT" -eq 1 ]; then
        JOB_NAME="${JOB_PREFIX}_${dataset}_${decay_type}_seed${seed}"
        OUT_FILE="${LOG_DIR_BASE}/lsf_logs/%J_${JOB_NAME}_out"
        ERR_FILE="${LOG_DIR_BASE}/lsf_logs/%J_${JOB_NAME}_err"

        bsub -J "${JOB_NAME}" \
          -gpu "${LSF_GPU}" \
          -n ${LSF_CORES} \
          -o "${OUT_FILE}" \
          -e "${ERR_FILE}" \
          -q "${LSF_QUEUE}" \
          "CUDA_VISIBLE_DEVICES=0 python main.py \
            --dataset ${dataset} \
            --epochs ${EPOCHS} \
            --batch-size ${BATCH_SIZE} \
            --test-batch-size ${TEST_BATCH_SIZE} \
            --lr ${LEARNING_RATE} \
            --weight-decay ${WEIGHT_DECAY} \
            --warmup-steps ${WARMUP_STEPS} \
            --decay_on ${decay_type} \
            --seed ${seed} \
            --log_dir ${LOG_DIR_BASE} \
            --save-model ${EXTRA_FLAGS}"
      else
        CUDA_VISIBLE_DEVICES=0 python main.py \
          --dataset ${dataset} \
          --epochs ${EPOCHS} \
          --batch-size ${BATCH_SIZE} \
          --test-batch-size ${TEST_BATCH_SIZE} \
          --lr ${LEARNING_RATE} \
          --weight-decay ${WEIGHT_DECAY} \
          --warmup-steps ${WARMUP_STEPS} \
          --decay_on ${decay_type} \
          --seed ${seed} \
          --log_dir ${LOG_DIR_BASE} \
          --save-model ${EXTRA_FLAGS}
      fi

      echo "-----------------------------------------------------"
    done
  done
done

echo "All experiments finished."
echo "Final results summary saved in ${LOG_DIR_BASE}/results.csv"
if [ "$LSF_SUBMIT" -eq 0 ]; then
  python plot_results.py --log-dir ${LOG_DIR_BASE} --dataset cifar10
  python plot_results.py --log-dir ${LOG_DIR_BASE} --dataset cifar10 --plot-norms
  python plot_results.py --log-dir ${LOG_DIR_BASE} --dataset cifar100
  python plot_results.py --log-dir ${LOG_DIR_BASE} --dataset cifar100 --plot-norms
fi
