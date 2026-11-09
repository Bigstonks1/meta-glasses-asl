#!/usr/bin/env bash
# All comparison retrains (asl_ml.retrain), one after another. Run from anywhere:
#     bash scripts/run_retrain.sh 2>&1 | tee -a "$ASL_ARTIFACTS_ROOT/retrain.log"
# RUNS="i3d-scratch-vidaug-v1" bash scripts/run_retrain.sh    runs a subset.
# PYTHON=path/to/python        use a given interpreter instead of `uv run --group baselines python`.
# A run that fails is reported (FAILED <id> in the log) and the next one starts. A finished run
# (its eval results exist) is skipped, so the script can be restarted.
set -uo pipefail
cd "$(dirname "$0")/.."
: "${ASL_DATA_ROOT:?set ASL_DATA_ROOT}" "${ASL_ARTIFACTS_ROOT:?set ASL_ARTIFACTS_ROOT}"
export PYTHONIOENCODING=utf-8

py() { if [ -n "${PYTHON:-}" ]; then "$PYTHON" "$@"; else uv run --group baselines python "$@"; fi; }
ids=$(py -c "import asl_ml.retrain_progress as p; print(' '.join(p.run_ids()))")

for id in ${RUNS:-$ids}; do
    if [ -f "$ASL_ARTIFACTS_ROOT/eval/$id/results.csv" ]; then
        echo "=== skip $id (results exist)"
        continue
    fi
    echo "=== $id ($(date)) ==="
    if ! py -m asl_ml.retrain --run "$id" --overwrite; then
        echo "FAILED $id"
    fi
done
echo "=== all done ($(date)) ==="
