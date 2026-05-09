set -euo pipefail

MODEL="meta-llama/meta-llama-3.2-1b-instruct"

LORA_R_LIST=(16)

DATASET_LIST=(boolq piqa siqa obqa qnli multi_nli)

for DATASET in "${DATASET_LIST[@]}"; do
for LORA_R in "${LORA_R_LIST[@]}"; do

    EXP_NAME="Llama3.2-1b_instruct_${DATASET}_LoRAMuon_rank_${LORA_R}"
    echo "==============================================================="
    echo "Starting: ${EXP_NAME}"
    echo "==============================================================="

    python main.py \
        --run-name "${EXP_NAME}" \
        --optimizer LoRAMuon \
        --model "${MODEL}" \
        --dataset "${DATASET}" \
        --steps 2000 \
        --seed 42 \
        --log-wandb \
        --block-size 512 \
        --lr-a 0.01 \
        --lr-b 0.005 \
        --muon-momentum 0.95 \
        --muon-nesterov \
        --muon-ns-steps 6 \
        --loss-alpha 1 \
        --use-momentum \
        --momentum-cf 0.9 \
        --lr-scheduler linear \
        --lr-inner 0.01 \
        --power-iter-steps 2 \
        --inner-steps 8 \
        --max-delta-norm 0.003 \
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
