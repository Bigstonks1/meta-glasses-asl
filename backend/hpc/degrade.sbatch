#!/bin/bash
# Template: degrade videos and re-extract landmarks on a CPU node (asl_ml.degrade).
# Unverified against the cluster: adjust partition/account/modules to your site.
# Needs the videos (keep them in your private space: the ASL Citizen license forbids
# redistribution). Writes $DATA/landmarks/asl_citizen/<condition>/ in place (resumable).
#
#   sbatch hpc/degrade.sbatch                                          # E2: all conditions, test split
#   sbatch --export=ALL,SPLITS="train",CONDITIONS="glasses_like res360 crf36 view_mild motion_mild" \
#       hpc/degrade.sbatch                                             # E3: train-split versions
#
#SBATCH --job-name=glasssign-degrade
#SBATCH --partition=cpu            # site-specific
#SBATCH --cpus-per-task=32
#SBATCH --mem=64G
#SBATCH --time=24:00:00
#SBATCH --output=logs/%x-%j.out

set -euo pipefail
CONDITIONS=${CONDITIONS:-all}
SPLITS=${SPLITS:-test}
REPO_BACKEND=${REPO_BACKEND:-$HOME/meta-glasses-asl/backend}
export ASL_DATA_ROOT=${ASL_DATA_ROOT:-$HOME/asl-data}

cd "$REPO_BACKEND"
mkdir -p logs
uv sync --frozen

args=()
for c in $CONDITIONS; do args+=(--condition "$c"); done
for s in $SPLITS; do args+=(--split "$s"); done
# If `import cv2` fails with libGL.so.1, load your site's mesa/OpenGL module first.
uv run python -m asl_ml.degrade --vocab configs/vocab_250.json "${args[@]}" \
    --workers "${SLURM_CPUS_PER_TASK:-8}"
