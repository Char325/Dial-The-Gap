#!/bin/bash
# E3b: difficulty-matched P1 (P1m), scored like E3. CPU only. Commit docs/E3B_PREREGISTRATION.md first.
#SBATCH -p batch
#SBATCH -c 8
#SBATCH --mem=32G
#SBATCH --time=01:00:00
#SBATCH -J dtg-e3b
#SBATCH -o logs/%x-%j.out
set -euo pipefail
cd "$SLURM_SUBMIT_DIR"; source setup/env.sh

python scripts/e3b_predict.py
