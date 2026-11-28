#!/bin/bash
# E1 on saved features and trained heads. CPU is enough: it projects ~160k vectors through
# small heads and scores 1,000 x 1,000 similarity matrices.
#SBATCH -p batch
#SBATCH -c 8
#SBATCH --mem=32G
#SBATCH --time=01:00:00
#SBATCH -J dtg-e1
#SBATCH -o logs/%x-%j.out
set -euo pipefail
cd "$SLURM_SUBMIT_DIR"; source setup/env.sh

python scripts/e1_baseline.py --split "${SPLIT:-dev}"     # sbatch --export=ALL,SPLIT=test slurm/e1.sbatch
