#!/usr/bin/env bash
set -euo pipefail

MODEL="meta-llama/meta-llama-3.2-1b-instruct"

LORA_R_LIST=(16)
DATASET_LIST=(piqa siqa obqa qnli multi_nli)

for DATASET in "${DATASET_LIST[@]}"; do
for LORA_R in "${LORA_R_LIST[@]}"; do

    EXP_NAME="riem_sgd_Llama3.2-1b_instruct_${DATASET}_lr0.005_mom0.85_r${LORA_R}"
    echo "==============================================================="
    echo "Starting: ${EXP_NAME}"
    echo "==============================================================="

    python main.py \
        --run-name "${EXP_NAME}" \
        --optimizer "riemannian_sgd" \
        --model "${MODEL}" \
        --dataset "${DATASET}" \
        --steps 2500 \
        --seed 42 \
        --log-wandb \
        --block-size 512 \
        --lr-a 0.005 \
        --riemannian-momentum 0.85 \
        --train-batch-size 8 \
        --grad-accum-steps 4 \
        --eval-every 250 \
        --grad-clip-norm 1 \
        --rsvd-init --rsvd-q 15 --rsvd-scale 0.0 \
        --lr-scheduler linear \
        --lora-r "${LORA_R}" \
        --lora-alpha "${LORA_R}" \
        --lora-target-modules k_proj q_proj v_proj \
        --lora-dropout 0.05 \
        --lora-bias none

done
done
