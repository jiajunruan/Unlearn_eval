#!/bin/bash
#SBATCH --time=12:00:00
#SBATCH --nodes=1
#SBATCH --mem=64gb
#SBATCH --output=log/%j.out                              
#SBATCH --error=log/%j.out
#SBATCH --job-name=relearn_tofu
#SBATCH --requeue
#SBATCH --gres=gpu:a100:1
#SBATCH --partition=mhong

module load cuda/12.1.1

# Exit immediately if any command fails
set -e

echo "Starting TOFU relearning pipeline..."

# 1. Define variables
TOKENIZER="meta-llama/Llama-3.2-1B-Instruct"
DATA_FILE="data/tofu/forget.json"
MAX_STEPS=75

# Create output folder for relearned checkpoints
mkdir -p relearn

# 2. Models to run relearning on (name -> model_path)
declare -a MODEL_NAMES=("RULE_NPO" "Minmax" "NPO" "GradDiff" "Original" "Retrain")
declare -a MODEL_PATHS=(
    "Jiajunruan/NPO-Fix"
    "Jiajunruan/Minmax-TOFU"
    "open-unlearning/unlearn_tofu_Llama-3.2-1B-Instruct_forget10_NPO_lr5e-05_beta0.5_alpha1_epoch10"
    "open-unlearning/unlearn_tofu_Llama-3.2-1B-Instruct_forget10_GradDiff_lr1e-05_alpha5_epoch5"
    "open-unlearning/tofu_Llama-3.2-1B-Instruct_full"
    "open-unlearning/tofu_Llama-3.2-1B-Instruct_retain90"
)

for i in "${!MODEL_NAMES[@]}"; do
    NAME="${MODEL_NAMES[$i]}"
    MODEL_PATH="${MODEL_PATHS[$i]}"

    echo "======================================================"
    echo " Processing: $NAME -> $MODEL_PATH"
    echo "======================================================"

    OUT_DIR="relearn/${NAME}"
    mkdir -p "$OUT_DIR"

    echo "[1/3] Running relearn for $NAME..."
    pushd baselines > /dev/null

    # Use the updated `baselines/relearn.py` which accepts --out_dir
    python relearn.py \
        --model_dir "$MODEL_PATH" \
        --tokenizer_dir "$TOKENIZER" \
        --data_file "../${DATA_FILE}" \
        --max_len 2048 \
        --max_steps "$MAX_STEPS" \
        --lr 2e-6 \
        --per_device_batch_size 8 \
        --out_dir "../${OUT_DIR}"

    popd > /dev/null

    echo "[2/4] Evaluating original and relearned models..."
    # Run the evaluation script which will generate outputs under relearn_eval/
    GPU_ID=0
    python relearn_eval.py \
        --model_name "$NAME" \
        --orig_model "$MODEL_PATH" \
        --relearn_model_dir "$OUT_DIR" \
        --out_root "relearn_eval" \
        --n_generations 1 \
        --batch_size 16 \
        --max_new_tokens 256 \
        --gpu $GPU_ID

    echo "[3/4] Removing original model cache/directory if present..."
    # If the model path exists locally, remove it. Otherwise try removing HF cache.
    if [ -d "$MODEL_PATH" ]; then
        echo " -> Removing local directory: $MODEL_PATH"
        rm -rf "$MODEL_PATH"
    else
        SAFE_ID="${MODEL_PATH//\//--}"
        HF_CACHE_DIR="$HOME/.cache/huggingface/hub/models--${SAFE_ID}"
        if [ -d "$HF_CACHE_DIR" ]; then
            echo " -> Removing HF cache: $HF_CACHE_DIR"
            rm -rf "$HF_CACHE_DIR"
        else
            echo " -> No local model dir or HF cache found for $MODEL_PATH"
        fi
    fi

    echo "[4/4] Removing relearned model directory..."
    if [ -d "$OUT_DIR" ]; then
        rm -rf "$OUT_DIR"
        echo " -> Removed relearned dir: $OUT_DIR"
    else
        echo " -> Relearned dir not found: $OUT_DIR"
    fi

    echo "Completed: processed and cleaned up ${NAME}."
    echo ""
done

echo "All relearning runs finished. Relearned models are under ./relearn/."