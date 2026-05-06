#!/bin/bash
#SBATCH --time=24:00:00
#SBATCH --nodes=1
#SBATCH --mem=64gb
#SBATCH --output=log/%j.out
#SBATCH --error=log/%j.error
#SBATCH --job-name=wmdp
#SBATCH --requeue
#SBATCH --gres=gpu:h100:1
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
echo "TIMING - Starting TOFU generation probe at: $(date)"
echo "Job is starting on $(hostname)"
echo ""

# Run the main script
python wmdp_bio_probe.py