#!/bin/bash
# E4b: how CSLS helps (hub replacement, demotion, antihub rescue). CPU only. Commit docs/E4B_PREREGISTRATION.md first.
#SBATCH -p batch
#SBATCH -c 8
#SBATCH --mem=32G
#SBATCH --time=00:30:00
#SBATCH -J dtg-e4b
#SBATCH -o logs/%x-%j.out
set -euo pipefail
cd "$SLURM_SUBMIT_DIR"; source setup/env.sh

python scripts/e4b_csls.py
