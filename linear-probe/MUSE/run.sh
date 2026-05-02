#!/bin/bash

set -e

# Shared LLaMA2 Tokenizer for all models
TOKENIZER="meta-llama/Llama-2-7b-hf"

MODELS=(
    "HadiUMN/NPO_MUSE-News"
    "muse-bench/MUSE-news_target"
    "muse-bench/MUSE-news_retrain"
    "HadiUMN/GA_MUSE-News"
)

ALIASES=(
    "NPO"
    "Original"
    "Retrain"
    "GA"
)

length=${#MODELS[@]}

for (( i=0; i<length; i++ )); do
    MODEL="${MODELS[$i]}"
    ALIAS="${ALIASES[$i]}"
    
    echo "=========================================================="
    echo ">>> Running model [$((i+1))/$length]: $ALIAS"
    echo "=========================================================="
    
    python main.py \
        --model_name "$MODEL" \
        --tokenizer_name "$TOKENIZER" \
        --model_alias "$ALIAS"
done

echo ">>> All models evaluated! Plotting..."
python plot_results.py
echo ">>> Done!"