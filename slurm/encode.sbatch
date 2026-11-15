#!/bin/bash
# Encode every dataset with every frozen encoder (CLIP B/32, CLIP L/14, LAION-CLAP) on one GPU.
# Finished outputs are skipped, so if it hits the time limit just submit it again.
#SBATCH -p gpu --gres=gpu:1
#SBATCH -c 8
#SBATCH --mem=32G
#SBATCH --time=06:00:00
#SBATCH -J dtg-encode
#SBATCH -o logs/%x-%j.out
set -euo pipefail
cd "$SLURM_SUBMIT_DIR"; source setup/env.sh

nvidia-smi --query-gpu=name,memory.total --format=csv
python scripts/encode.py
