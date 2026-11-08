#!/bin/bash
# Template: train one config on a single GPU, then evaluate on the clean test split and every
# degraded condition whose landmarks were staged (asl_ml.evaluate --degradations).
# Unverified against the cluster: adjust partition/account/modules to your site.
#
#   sbatch --export=ALL,CONFIG=configs/train_transformer.yaml hpc/train.sbatch
#
#SBATCH --job-name=glasssign-train
#SBATCH --partition=gpu            # site-specific
#SBATCH --gres=gpu:l40s:1          # or --gpus=1
#SBATCH --cpus-per-task=8
#SBATCH --mem=32G
#SBATCH --time=06:00:00
#SBATCH --output=logs/%x-%j.out

set -euo pipefail
CONFIG=${CONFIG:-configs/train_transformer.yaml}
REPO_BACKEND=${REPO_BACKEND:-$HOME/meta-glasses-asl/backend}
# Landmark cache + splits + vocab-subset only (no videos needed for training).
DATA_SRC=${DATA_SRC:-$HOME/asl-data}
export ASL_ARTIFACTS_ROOT=${ASL_ARTIFACTS_ROOT:-$REPO_BACKEND/../artifacts}

# Copy the data to node-local scratch for fast reads (falls back to reading in place).
SCRATCH=${TMPDIR:-/tmp}/glasssign-$SLURM_JOB_ID
mkdir -p "$SCRATCH"
rsync -a "$DATA_SRC/asl_citizen/splits" "$SCRATCH/asl_citizen/"
rsync -a "$DATA_SRC/landmarks" "$SCRATCH/"
export ASL_DATA_ROOT=$SCRATCH

cd "$REPO_BACKEND"
mkdir -p logs
uv sync --frozen
nvidia-smi || true

uv run python -m asl_ml.train --config "$CONFIG" --device cuda
MODEL_ID=$(uv run python -c "import yaml,sys; print(yaml.safe_load(open(sys.argv[1]))['model_id'])" "$CONFIG")
uv run python -m asl_ml.evaluate --model-dir "$ASL_ARTIFACTS_ROOT/models/$MODEL_ID" \
    --condition clean=landmarks/asl_citizen/clean --degradations --select-threshold 0.90 \
    --device cuda

rm -rf "$SCRATCH"
