#!/bin/bash
#SBATCH -p batch
#SBATCH -c 8
#SBATCH --mem=16G
#SBATCH --time=03:00:00
#SBATCH -J dtg-prep-vggsound
#SBATCH -o logs/%x-%j.out
cd "$SLURM_SUBMIT_DIR"; source setup/env.sh
module load ffmpeg/7.1-7dmq

python scripts/data/prep_vggsound.py --workers 8