#!/bin/bash
# E3: predict E2's curves from training data (P1, P2, baselines) and score against E2 test. CPU only.
#SBATCH -p batch
#SBATCH -c 8
#SBATCH --mem=32G
#SBATCH --time=01:00:00
#SBATCH -J dtg-e3
#SBATCH -o logs/%x-%j.out
set -euo pipefail
cd "$SLURM_SUBMIT_DIR"; source setup/env.sh

python scripts/e3_predict.py
