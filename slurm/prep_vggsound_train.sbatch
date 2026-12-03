#!/bin/bash
# Download one Loie/VGGSound shard (~17 GB), extract frame + audio for its train-split clips,
# then delete the shard. Pick the shard at submit time (0-19):
#   sbatch --export=ALL,SHARD=00 slurm/prep_vggsound_train.sbatch
#   sbatch --export=ALL,SHARD=01 slurm/prep_vggsound_train.sbatch
#SBATCH -p batch
#SBATCH -c 8
#SBATCH --mem=16G
#SBATCH --time=06:00:00
#SBATCH -J dtg-prep-vggsound-train
#SBATCH -o logs/%x-%j.out
set -euo pipefail
cd "$SLURM_SUBMIT_DIR"; source setup/env.sh
module load ffmpeg/7.1-7dmq

SHARD=$(printf "%02d" "${SHARD:-0}")
mkdir -p "$DTG_RAW/vggsound"
if [ ! -s "$DTG_RAW/vggsound/vggsound.csv" ]; then
  hf download Loie/VGGSound vggsound.csv --repo-type dataset --local-dir "$DTG_RAW/vggsound"
fi
hf download Loie/VGGSound "vggsound_${SHARD}.tar.gz" --repo-type dataset --local-dir "$DTG_RAW/vggsound"
python scripts/data/prep_vggsound_train.py --shard "$((10#$SHARD))" --workers 8
rm "$DTG_RAW/vggsound/vggsound_${SHARD}.tar.gz"
echo "Done shard $SHARD: $(date)"
