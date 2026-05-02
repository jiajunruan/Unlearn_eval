#!/bin/bash
#SBATCH --time=24:00:00
#SBATCH --nodes=1
#SBATCH --mem=64gb
#SBATCH --output=log/%j.out                              
#SBATCH --error=log/%j.out
#SBATCH --job-name=wmdp_generation_probe
#SBATCH --requeue
#SBATCH --gres=gpu:a100:1
#SBATCH --partition=mhong

# Create log directory if it doesn't exist
mkdir -p log

# Benchmark info
echo "GPU availability:"
nvidia-smi
echo ""
echo "Python executable:"
which python3
echo ""
echo "TIMING - Starting WMDP generation probe at: $(date)"
echo "Job is starting on $(hostname)"
echo ""

# Run the main script
python main.py
