#!/bin/bash
# E2b: covariance and projection dials. CPU only. Run SPLIT=dev first, commit selection.json, then SPLIT=test once.
#   sbatch --export=ALL,SPLIT=dev  slurm/e2b.sbatch
#   sbatch --export=ALL,SPLIT=test slurm/e2b.sbatch
#SBATCH -p batch
#SBATCH -c 8
#SBATCH --mem=32G
#SBATCH --time=02:00:00
#SBATCH -J dtg-e2b
#SBATCH -o logs/%x-%j.out
set -euo pipefail
cd "$SLURM_SUBMIT_DIR"; source setup/env.sh
: "${SPLIT:?set SPLIT=dev or SPLIT=test}"

python scripts/e2b_dials.py --split "$SPLIT"
