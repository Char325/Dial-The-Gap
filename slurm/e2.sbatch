#!/bin/bash
# E2 λ sweep on saved features and trained heads. CPU only.
# Expect roughly 15-20 min on dev and about an hour on test (CSLS is most of it; --no-csls halves it).
#   sbatch slurm/e2.sbatch                            # dev
#   sbatch --export=ALL,SPLIT=test slurm/e2.sbatch    # test, once the dev curves are read
#SBATCH -p batch
#SBATCH -c 8
#SBATCH --mem=32G
#SBATCH --time=02:00:00
#SBATCH -J dtg-e2
#SBATCH -o logs/%x-%j.out
set -euo pipefail
cd "$SLURM_SUBMIT_DIR"; source setup/env.sh

python scripts/e2_dial.py --split "${SPLIT:-dev}"
