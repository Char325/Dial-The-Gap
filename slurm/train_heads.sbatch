#!/bin/bash
# Train every bridge head (each image/audio encoder x each seed) on saved features.
# Finished heads are skipped, so if it hits the time limit just submit it again.
#SBATCH -p gpu --gres=gpu:1
#SBATCH -c 4
#SBATCH --mem=32G
#SBATCH --time=02:00:00
#SBATCH -J dtg-heads
#SBATCH -o logs/%x-%j.out
set -euo pipefail
cd "$SLURM_SUBMIT_DIR"; source setup/env.sh

nvidia-smi --query-gpu=name,memory.total --format=csv
python scripts/train_heads.py
