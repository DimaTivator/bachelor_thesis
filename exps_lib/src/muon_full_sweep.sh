#!/usr/bin/env bash
set -euo pipefail

MODEL="meta-llama/meta-llama-3.2-1b-instruct"
DATASET_LIST=(boolq piqa siqa obqa qnli multi_nli)

LR_LIST=(3e-2)

for LR in "${LR_LIST[@]}"; do
for DATASET in "${DATASET_LIST[@]}"; do

    EXP_NAME="Llama3.2-1b_instruct_${DATASET}_muon_full_2500_steps_lr${LR}"
    echo "==============================================================="
    echo "Starting: ${EXP_NAME}"
    echo "==============================================================="

    python main.py \
        --run-name "${EXP_NAME}" \
        --optimizer "muon_full" \
        --model "${MODEL}" \
        --dataset "${DATASET}" \
        --steps 2500 \
        --seed 42 \
        --log-wandb \
        --block-size 512 \
        --lr-a "${LR}" \
        --muon-momentum 0.95 \
        --muon-ns-steps 5 \
        --train-batch-size 4 \
        --grad-accum-steps 8 \
        --eval-every 250 \
        --lora-target-modules k_proj q_proj v_proj

done
done
