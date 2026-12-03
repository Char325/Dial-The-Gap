#!/bin/bash
# E5a (value of the bridge) then E5b (fresh re-test). CPU only. Needs the encoded VGGSound train shards.
# Commit docs/E5_PREREGISTRATION.md first. The first run also writes the fixed E5 split (manifests/e5_*_ids.txt).
#SBATCH -p batch
#SBATCH -c 8
#SBATCH --mem=48G
#SBATCH --time=03:00:00
#SBATCH -J dtg-e5
#SBATCH -o logs/%x-%j.out
set -euo pipefail
cd "$SLURM_SUBMIT_DIR"; source setup/env.sh

python scripts/e5_bridge_value.py
python scripts/e5b_confirm.py
