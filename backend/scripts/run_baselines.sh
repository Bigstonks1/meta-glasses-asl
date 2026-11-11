#!/usr/bin/env bash
# Full external-baseline evaluation (asl_ml.baselines) on the ASL Citizen test split.
# Run from backend/ after E3 has finished (uses the GPU when present):
#     bash scripts/run_baselines.sh 2>&1 | tee "$ASL_ARTIFACTS_ROOT/baselines.log"
# MODELS="kaggle-islr-1st asl-citizen-stgcn" bash scripts/run_baselines.sh  runs a subset.
# Rough runtimes (idle laptop, GPU): landmark models ~0.5-1 h each (13 conditions), video models
# ~0.5 h clean + ~2-2.5 h glasses_like each; ~7-9 h in all. Landmark and video models can run in
# two shells at once (MODELS=...) since the slow parts differ (CPU decode vs npz/TFLite).
# Results: $ASL_ARTIFACTS_ROOT/eval/baselines/<model>/{comparison.md,external/,ours/}.
set -euo pipefail
cd "$(dirname "$0")/.."
: "${ASL_DATA_ROOT:?set ASL_DATA_ROOT}" "${ASL_ARTIFACTS_ROOT:?set ASL_ARTIFACTS_ROOT}"
export PYTHONIOENCODING=utf-8

landmark_models="kaggle-islr-1st asl-citizen-stgcn openhands-wlasl-stgcn openhands-wlasl-slgcn"
video_models="asl-citizen-i3d wlasl-i3d"
run() { uv run --group baselines python -m asl_ml.baselines "$@"; }

for m in ${MODELS:-$landmark_models $video_models}; do
    echo "=== $m ($(date)) ==="
    case " $video_models " in
        *" $m "*) run --model "$m" --condition clean --condition glasses_like ;;
        *) run --model "$m" --degradations ;;
    esac
done
