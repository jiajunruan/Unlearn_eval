#!/bin/bash


module load cuda/12.1.1

# Configuration
TOKENIZER="meta-llama/Llama-3.2-1B-Instruct"
CSV_FILE="gsm8k_tofu_results.csv"

declare -a MODEL_NAMES=(
    "RULE_NPO" 
    "Minmax" 
    "NPO" 
    "GradDiff" 
    "Original" 
    "Retrain"
)

declare -a MODEL_PATHS=(
    "Jiajunruan/NPO-Fix"
    "Jiajunruan/Minmax-TOFU"
    "open-unlearning/unlearn_tofu_Llama-3.2-1B-Instruct_forget10_NPO_lr5e-05_beta0.5_alpha1_epoch10"
    "open-unlearning/unlearn_tofu_Llama-3.2-1B-Instruct_forget10_GradDiff_lr1e-05_alpha5_epoch5"
    "open-unlearning/tofu_Llama-3.2-1B-Instruct_full"
    "open-unlearning/tofu_Llama-3.2-1B-Instruct_retain90"
)

# Loop through the arrays
for i in "${!MODEL_NAMES[@]}"; do
    MODEL_ALIAS="${MODEL_NAMES[$i]}"
    MODEL_PATH="${MODEL_PATHS[$i]}"
    
    echo "======================================================"
    echo "Evaluating: ${MODEL_ALIAS}"
    echo "Model Path: ${MODEL_PATH}"
    echo "Tokenizer : ${TOKENIZER}"
    echo "======================================================"
    
    CUDA_VISIBLE_DEVICES=1 python eval.py \
        --model "${MODEL_PATH}" \
        --tokenizer "${TOKENIZER}" \
        --model_alias "${MODEL_ALIAS}" \
        --csv_file "${CSV_FILE}" \
#         --use_cot_prompt 
        
done

echo "Batch 2 complete. Results are logged in ${CSV_FILE}"