#!/bin/bash
# E4: hubness (H1-H3), pseudo-pair hubness (H4), residual structure (H5). CPU only.
# Commit docs/E4_PREREGISTRATION.md first.
#SBATCH -p batch
#SBATCH -c 8
#SBATCH --mem=48G
#SBATCH --time=01:30:00
#SBATCH -J dtg-e4
#SBATCH -o logs/%x-%j.out
set -euo pipefail
cd "$SLURM_SUBMIT_DIR"; source setup/env.sh

python scripts/e4_mechanism.py
