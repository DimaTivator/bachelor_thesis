#!/usr/bin/env bash
set -euo pipefail

MODEL="meta-llama/meta-llama-3.2-1b-instruct"
DATASET_LIST=(piqa siqa obqa qnli multi_nli)

LR_LIST=(1e-4)

for LR in "${LR_LIST[@]}"; do
for DATASET in "${DATASET_LIST[@]}"; do

    EXP_NAME="Llama3.2-1b_instruct_${DATASET}_lora_rite_2500_steps_lr${LR}"
    echo "==============================================================="
    echo "Starting: ${EXP_NAME}"
    echo "==============================================================="

    python main.py \
        --run-name "${EXP_NAME}" \
        --optimizer "lora_rite" \
        --model "${MODEL}" \
        --dataset "${DATASET}" \
        --steps 2500 \
        --seed 42 \
        --log-wandb \
        --block-size 512 \
        --lr-a "${LR}" \
        --lora-rite-beta1 0.9 \
        --lora-rite-beta2 0.999 \
        --lora-rite-eps 1e-6 \
        --lora-rite-clip 1.0 \
        --weight-decay 0.0 \
        --train-batch-size 8 \
        --grad-accum-steps 4 \
        --eval-every 250 \
        --lora-r 16 \
        --lora-alpha 16 \
        --lora-target-modules k_proj q_proj v_proj \
        --lora-dropout 0.05 \
        --lora-bias none

done
done
