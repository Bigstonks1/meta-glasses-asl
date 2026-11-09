# External baselines: published pre-trained models vs. ours

Generated tables, copied verbatim from `asl_ml.baselines` output
(`<artifacts>/eval/baselines/<model>/comparison.md`). Aggregate metrics only; no data, landmarks,
or weights.

- Test set: ASL Citizen **test-split** clips (11 unseen signers), the clips of the signs each model
  shares with `vocab_250.json`, on landmarks / videos from the same degradation pipeline as E2.
  Scores are restricted to the shared signs for both models, so numbers in a table are comparable
  only within that table. Mappings: `backend/configs/baselines/<model>.csv`.
- `<model>.md`: external model vs. `transformer-hpl-v1` (E1). `<model>.vs-vidaug.md`: vs.
  `transformer-hpl-vidaug-v1` (E3), on clean and `glasses_like` only; "ours" in those files means
  the video-augmented model. Differences are paired bootstrap 95% CIs. No τ (ranking metrics only).
- Landmark models run on clean and all 12 degradations; video models (I3D) on clean and
  `glasses_like` only.

| Model | Trained on | Input | Shared signs | Clips |
|---|---|---|---:|---:|
| `kaggle-islr-1st` | Google ISLR (Kaggle, consented) | landmarks | 220 | 2,710 |
| `asl-citizen-stgcn` | ASL Citizen train split, 2,731 glosses | landmarks | 250 | 3,184 |
| `asl-citizen-i3d` | ASL Citizen train split, 2,731 glosses | video | 250 | 3,184 |
| `openhands-wlasl-stgcn` | **WLASL-trained** | landmarks | 222 | 2,825 |
| `openhands-wlasl-slgcn` | **WLASL-trained** | landmarks | 222 | 2,825 |
| `wlasl-i3d` | **WLASL-trained** | video | 222 | 2,825 |

WLASL-trained models are run under the evaluation exception in `AGENTS.md`.

## Findings (2026-11-08), top-1 %

| Model | Clean: ext vs E1 | `glasses_like`: ext vs E1 | Clean: ext vs vid-aug | `glasses_like`: ext vs vid-aug |
|---|---:|---:|---:|---:|
| `kaggle-islr-1st` | 81.03 vs 82.69 | 67.31 vs 60.89 | 81.03 vs 85.24 | 67.31 vs 73.06 |
| `asl-citizen-stgcn` | 81.60 vs 81.56 | 39.10 vs 59.52 | 81.60 vs 84.20 | 39.10 vs 72.14 |
| `asl-citizen-i3d` | 85.33 vs 81.56 | 27.58 vs 59.52 | not run | not run |
| `openhands-wlasl-stgcn` (WLASL-trained) | 28.32 vs 82.51 | 10.80 vs 60.81 | 28.32 vs 85.27 | 10.80 vs 73.45 |
| `openhands-wlasl-slgcn` (WLASL-trained) | 40.25 vs 82.51 | 23.08 vs 60.81 | 40.25 vs 85.27 | 23.08 vs 73.45 |
| `wlasl-i3d` (WLASL-trained) | 11.15 vs 82.51 | 4.07 vs 60.81 | not run | not run |

- On clean video only `asl-citizen-i3d` beats E1 (+3.77, CI +2.26 to +5.28); `asl-citizen-stgcn`
  ties it.
- `kaggle-islr-1st` is the only baseline that beats E1 on `glasses_like` (+6.42, CI +4.28 to
  +8.71), without any glasses-specific training.
- `transformer-hpl-vidaug-v1` beats every landmark baseline on both conditions. Only it was
  trained on `glasses_like`, so that condition's gap is not a like-for-like architecture
  comparison.
- `asl-citizen-i3d` loses 57.75 points from clean to `glasses_like`, more than any pose model
  here.

**Caveats.** The ASL Citizen models trained on the same split as ours, a different match to the
test data than Kaggle's or the WLASL models'. The WLASL-trained scores are not a verdict on those
models: a preprocessing mismatch has not been ruled out.

`wlasl-i3d` first crashed on a `glasses_like` clip too short for I3D's pooling. Clips under 9
frames are now padded with their last frame, for that model only; its scores come from the rerun.

Reproduce (from `backend/`, with `ASL_DATA_ROOT` / `ASL_ARTIFACTS_ROOT` set):

```
MODELS=kaggle-islr-1st bash scripts/run_baselines.sh    # or omit MODELS for all six
uv run --group baselines python -m asl_ml.baselines --model <model> \
    --ours <artifacts>/models/transformer-hpl-vidaug-v1 \
    --condition clean --condition glasses_like --out <artifacts>/eval/baselines-vs-vidaug/<model>
```
