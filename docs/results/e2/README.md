# E2: robustness to simulated glasses degradations

Generated tables, copied verbatim from `asl_ml.evaluate` output (`<artifacts>/eval/<model_id>/`).
Aggregate metrics only; no data, landmarks, or weights.

- Test set: the same 3,184 ASL Citizen **test-split** clips as E1 (11 unseen signers, 250 signs).
  Each condition re-encodes every clip with `asl_ml.degrade` (`backend/configs/degradations.yaml`)
  and re-extracts landmarks; 0 clips failed. Deltas are paired bootstrap vs. `clean`.
- Models: the E1 models, unchanged (no retraining on degraded data; that is E3).
- `glasses_like` is calibrated from Oakley Meta HSTN stream specs plus one normal-distance HSTN
  clip (calibration only, never test data). It is a simulation, not the real glasses test set.
- Three versions of each table; top-1/top-5 are identical (scaling preserves ranking), only
  coverage / acc. @τ change:
  - `*.uncalibrated.md`: original scores, τ from E1 (90% val precision).
  - `*.tau90.md`: after temperature scaling (`asl_ml.calibrate`, T fit on clean val,
    `*.calibration.json`), τ re-picked on val for 90% precision.
  - `*.md` (**current**): calibrated, τ picked on val for **95%** precision (`*.threshold.json`).
    Chosen because the 90% val target gave only ~85% on the unseen test signers.

## Findings (2026-11-08)

- Resolution 360 px, crf23 and 15 fps cost under ~1 point top-1 (CIs include or touch 0).
- Single factors stay small: crf36 about -3, view_strong -5 to -7, motion_strong about -4; only
  crf42 is large (about -11).
- `glasses_like` costs **-22.1** (transformer, 81.6 -> 59.5) and **-21.2** (ST-GCN, 73.7 -> 52.5)
  points top-1, far more than its components individually: the factors compound.
- The transformer stays ahead under every condition; both lose about the same under `glasses_like`.
- Temperature scaling lowered val ECE (transformer 0.117 -> 0.045, ST-GCN 0.054 -> 0.035) but did
  not close the τ gap: accuracy on accepted test clips stays ~84.7% (target 90%, met on val) and
  falls to ~70% under `glasses_like`. The gap is a signer / domain shift, not val miscalibration.
- With τ at 95% val precision: transformer (τ 0.81) answers 74.5% of clean test clips at 93.3%
  accuracy and 43.1% of `glasses_like` clips at 89.4%; ST-GCN (τ 0.83) 56.5% at 93.2% and 34.1%
  at 85.4%. Under the domain shift the threshold mostly abstains rather than guessing: the gap
  shows up as lost coverage more than as wrong answers.

Reproduce (from `backend/`, with `ASL_DATA_ROOT` / `ASL_ARTIFACTS_ROOT` set):

```
uv run python -m asl_ml.degrade --vocab configs/vocab_250.json --split test --workers 6 \
    --condition res360 --condition crf23 ... --condition glasses_like
uv run python -m asl_ml.calibrate --model-dir <artifacts>/models/<model_id>
uv run python -m asl_ml.evaluate --model-dir <artifacts>/models/<model_id> \
    --condition clean=landmarks/asl_citizen/clean --select-threshold 0.95 --write-threshold
uv run python -m asl_ml.evaluate --model-dir <artifacts>/models/<model_id> \
    --condition clean=landmarks/asl_citizen/clean --degradations
```
