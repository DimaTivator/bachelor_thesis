#!/usr/bin/env bash
set -euo pipefail

LR_AB_LIST=("0.02,0.01")   # (lr-a, lr-b) pairs

LR_INNER_LIST=(0.01)

LORA_R_LIST=(16)

MAX_DELTA_NORM_LIST=(0.003)

DATASET_LIST=(boolq piqa siqa obqa qnli multi_nli)

for LR_AB in "${LR_AB_LIST[@]}"; do
for LR_INNER in "${LR_INNER_LIST[@]}"; do
for LORA_R in "${LORA_R_LIST[@]}"; do
for MAX_DELTA_NORM in "${MAX_DELTA_NORM_LIST[@]}"; do
for DATASET in "${DATASET_LIST[@]}"; do

    LR_A="${LR_AB%%,*}"
    LR_B="${LR_AB##*,}"

    EXP_NAME="Llama3.2-1b_instruct_boolq_SpectralADMM_rho_10_2500_steps_y_step_PI_lra${LR_A}_lrb${LR_B}_lri${LR_INNER}_r${LORA_R}_mdn${MAX_DELTA_NORM}"
    echo "==============================================================="
    echo "Starting: ${EXP_NAME}"
    echo "==============================================================="

    python main.py \
        --run-name "${EXP_NAME}" \
        --optimizer "SpectralADMM" \
        --model "meta-llama/meta-llama-3.2-1b-instruct" \
        --dataset "boolq" \
        --steps 2500 \
        --seed 42 \
        --log-wandb \
        --block-size 512 \
        --add-W \
        --lr-a "${LR_A}" \
        --lr-b "${LR_B}" \
        --weight-decay 0.0 \
        --loss-alpha 0.075 \
        --rho 10 \
        --use-momentum \
        --momentum-cf 0.95 \
        --lr-scheduler linear \
        --lr-inner "${LR_INNER}" \
        --inner-steps 5 \
        --y-step-admm power_iteration \
        --power-iter-steps 3 \
        --num-vectors 1 \
        --max-delta-norm "${MAX_DELTA_NORM}" \
        --train-batch-size 16 \
        --grad-accum-steps 2 \
        --eval-every 250 \
        --lora-r "${LORA_R}" \
        --lora-alpha "${LORA_R}" \
        --lora-target-modules k_proj q_proj v_proj \
        --lora-dropout 0.05 \
        --lora-bias none

    
done
done
done
done
done
