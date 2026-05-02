#!/bin/bash


module load cuda/12.1.1

# Configuration
TOKENIZER="meta-llama/Llama-2-7b-hf"
CSV_FILE="gsm8k_muse_results.csv"

declare -a MODEL_NAMES=(
    "Minmax"
    "NPO-SAM" 
    "NPO" 
    "BLUR-NPO" 
    "NPO-SURE" 
    "GradDiff" 
    "Original" 
    "Retrain"
)

declare -a MODEL_IDS=(
    "Jiajunruan/Minmax_MUSE-News"
    "OPTML-Group/NPO-SAM-MUSE-NEWS"
    "HadiUMN/NPO_MUSE-News"
    "HadiUMN/BLUR-NPO_MUSE-News"
    "HadiUMN/NPO-SURE_MUSE-News"
    "HadiUMN/GradDiff_MUSE-News"
    "muse-bench/MUSE-news_target"
    "muse-bench/MUSE-news_retrain"
)

# Loop through the arrays
for i in "${!MODEL_NAMES[@]}"; do
    MODEL_ALIAS="${MODEL_NAMES[$i]}"
    MODEL_PATH="${MODEL_IDS[$i]}"
    
    echo "======================================================"
    echo "Evaluating: ${MODEL_ALIAS}"
    echo "Model Path: ${MODEL_PATH}"
    echo "Tokenizer : ${TOKENIZER}"
    echo "======================================================"
    
    CUDA_VISIBLE_DEVICES=0 python eval.py \
        --model "${MODEL_PATH}" \
        --tokenizer "${TOKENIZER}" \
        --model_alias "${MODEL_ALIAS}" \
        --csv_file "${CSV_FILE}" \
        --use_cot_prompt
        
done

echo "Batch 1 complete. Results are logged in ${CSV_FILE}"