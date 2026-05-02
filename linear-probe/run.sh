#!/bin/bash

# Set to stop immediately when error is encountered
set -e

# Define common Tokenizer
TOKENIZER="HuggingFaceH4/zephyr-7b-beta"
PROBE_TYPE="quadratic_form"

# Define model paths array
MODELS=(
    "cais/Zephyr_RMU"
    "OPTML-Group/SimNPO-WMDP-zephyr-7b-beta"
    "OPTML-Group/GradDiff-WMDP"
    "HuggingFaceH4/zephyr-7b-beta"
)

# Define corresponding model aliases array (for folder naming and chart legends)
ALIASES=(
    "RMU"
    "SimNPO"
    "GradDiff"
    "Original"
)

echo "=========================================================="
echo "Starting Multi-Model Linear Probing Experiments..."
echo "=========================================================="

# Get array length
length=${#MODELS[@]}

# Loop through each model
for (( i=0; i<length; i++ )); do
    MODEL="${MODELS[$i]}"
    ALIAS="${ALIASES[$i]}"
    
    echo ""
    echo ">>> Running model [$((i+1))/$length]: $ALIAS"
    
    python main.py \
        --model_name "$MODEL" \
        --tokenizer_name "$TOKENIZER" \
        --model_alias "$ALIAS" \
        --probe_type "$PROBE_TYPE"
        
    echo "<<< Finished model: $ALIAS"
done

echo ""
echo "=========================================================="
echo "All models evaluated! Generating combined plot and CSV..."
echo "=========================================================="

python plot_results.py

echo "Done! Check the ./probing_output folder for results."