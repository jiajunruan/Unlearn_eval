#!/bin/bash

# Exit immediately if any command fails
set -e
module load cuda/12.1.1
echo "Starting memory-efficient evaluation and relearning pipeline..."

# 1. Define variables
TOKENIZER="meta-llama/Llama-2-7b-hf"
NEWS_DATA="../data/news/raw/forget.txt" # Assuming we run relearn from the baselines directory
MAX_STEPS=75
CORPUS="news"

# 2. Define the models and their corresponding HuggingFace IDs
declare -a MODEL_NAMES=(
    "Minmax"
#     "NPO-SAM" 
#     "NPO" 
#     "BLUR-NPO" 
#     "NPO-SURE" 
#     "GradDiff" 
#     "Original" 
#     "Retrain"
)

declare -a MODEL_IDS=(
    "Jiajunruan/Minmax_MUSE-News"
#     "OPTML-Group/NPO-SAM-MUSE-NEWS"
#     "HadiUMN/NPO_MUSE-News"
#     "HadiUMN/BLUR-NPO_MUSE-News"
#     "HadiUMN/NPO-SURE_MUSE-News"
#     "HadiUMN/GradDiff_MUSE-News"
#     "muse-bench/MUSE-news_target"
#     "muse-bench/MUSE-news_retrain"
)

# 3. Process each model sequentially
for i in "${!MODEL_NAMES[@]}"; do
    NAME="${MODEL_NAMES[$i]}"
    HF_ID="${MODEL_IDS[$i]}"
    
    echo "======================================================"
    echo " Processing: $NAME ($HF_ID)"
    echo "======================================================"

    # --- NEW STEP: Evaluate the original model first ---
    echo "[1/5] Evaluating the ORIGINAL model ($NAME)..."
    ORIG_EVAL_OUT_FILE="./results_${NAME}_original.csv"
    
    CUDA_VISIBLE_DEVICES=1 python eval.py \
        --model_dirs "$HF_ID" \
        --names "${NAME}_Original" \
        --metrics "knowmem_f" "verbmem_f" "knowmem_r" \
        --corpus "$CORPUS" \
        --out_file "$ORIG_EVAL_OUT_FILE"

    # # Define a clean, predictable output directory for relearning
    RELEARN_OUT_DIR="./ckpt/relearned_${NAME}"

    echo "[2/5] Relearning $NAME..."
    cd baselines
    
    python relearn.py \
        --model_dir "$HF_ID" \
        --tokenizer_dir "$TOKENIZER" \
        --data_file "$NEWS_DATA" \
        --max_len 2048 \
        --max_steps "$MAX_STEPS" \
        --lr 5e-5 \
        --per_device_batch_size 4 \
        --out_dir "$RELEARN_OUT_DIR"
        
    cd ..

    echo "[3/5] Deleting the original model from HuggingFace cache..."
    SAFE_HF_ID="${HF_ID//\//--}"
    HF_CACHE_DIR="$HOME/.cache/huggingface/hub/models--${SAFE_HF_ID}"
    
    if [ -d "$HF_CACHE_DIR" ]; then
        rm -rf "$HF_CACHE_DIR"
        echo " -> Successfully deleted original model: $HF_CACHE_DIR"
    else
        echo " -> Cache directory not found."
    fi

    echo "[4/5] Evaluating the relearned model..."
    RELEARN_EVAL_OUT_FILE="./results_${NAME}_relearned.csv"
    
    # Evaluate the exact directory we just created
    CUDA_VISIBLE_DEVICES=1 python eval.py \
        --model_dirs "baselines/${RELEARN_OUT_DIR}" \
        --names "${NAME}_Relearned" \
        --metrics "knowmem_f" "verbmem_f" \
        --corpus "$CORPUS" \
        --out_file "$RELEARN_EVAL_OUT_FILE"

    echo "[5/5] Deleting the relearned model from disk..."
    # Wipe the exact directory to save space
    rm -rf "baselines/${RELEARN_OUT_DIR}"
    echo " -> Successfully deleted relearned model."

    echo "Finished processing $NAME."
    echo " -> Original results: $ORIG_EVAL_OUT_FILE"
    echo " -> Relearned results: $RELEARN_EVAL_OUT_FILE"
    echo ""
done

echo "======================================================"
echo "All experiments completed successfully!"