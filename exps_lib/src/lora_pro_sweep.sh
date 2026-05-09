set -euo pipefail

MODEL="meta-llama/meta-llama-3.2-1b-instruct"

LR_LIST=(2e-4)

LORA_R_LIST=(16)

DATASET_LIST=(boolq piqa siqa obqa qnli multi_nli)

for DATASET in "${DATASET_LIST[@]}"; do
for LORA_R in "${LORA_R_LIST[@]}"; do
for LR in "${LR_LIST[@]}"; do

    EXP_NAME="lora_pro_Llama3.2-1b_instruct_${DATASET}_lr${LR}_r${LORA_R}_wd0.1"
    echo "==============================================================="
    echo "Starting: ${EXP_NAME}"
    echo "==============================================================="

    python main.py \
        --run-name "${EXP_NAME}" \
        --optimizer "lora_pro" \
        --model "${MODEL}" \
        --dataset "${DATASET}" \
        --steps 2500 \
        --seed 42 \
        --log-wandb \
        --block-size 512 \
        --lr-a "${LR}" \
        --adam-beta1 0.9 \
        --adam-beta2 0.999 \
        --adam-eps 1e-6 \
        --lora-pro-eps-inv 1e-6 \
        --weight-decay 0.1 \
        --lr-scheduler linear \
        --max-delta-norm 0.1 \
        --train-batch-size 4 \
        --grad-accum-steps 8 \
        --eval-every 250 \
        --lora-r "${LORA_R}" \
        --lora-alpha "${LORA_R}" \
        --lora-target-modules k_proj q_proj v_proj \
        --lora-dropout 0.05 \
        --lora-bias none

done
done
done
