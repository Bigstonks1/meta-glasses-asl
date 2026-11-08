# E1: baseline vs. transformer on clean data

Generated tables, copied verbatim from `asl_ml.evaluate` output (`<artifacts>/eval/<model_id>/`).
Aggregate metrics only; no data, landmarks, or weights.

- Test set: ASL Citizen **test-split signers** (11 signers unseen in training), 250-sign vocabulary
  (`backend/configs/vocab_250.json`), 3,184 clips. 95% CIs are clip-level bootstrap (1,000 resamples).
- Models: `stgcn-openhands27-v1` (`backend/configs/train_stgcn.yaml`) and `transformer-hpl-v1`
  (`backend/configs/train_transformer.yaml`), trained on the train split with best-val-top-1
  checkpointing, seed 0, on the local RTX 4060 (2026-11-07).
- τ (`*.threshold.json`) is selected on the val split for 90% precision on accepted predictions.
  The transformer's τ reaches only ~84% precision on the test signers (calibration gap across
  signers); temperature scaling is the planned fix.

Reproduce (from `backend/`, with `ASL_DATA_ROOT` / `ASL_ARTIFACTS_ROOT` set):

```
uv run python -m asl_ml.train --config configs/train_stgcn.yaml
uv run python -m asl_ml.train --config configs/train_transformer.yaml
uv run python -m asl_ml.evaluate --model-dir <artifacts>/models/<model_id> \
    --condition clean=landmarks/asl_citizen/clean --select-threshold 0.90 --write-threshold
```
