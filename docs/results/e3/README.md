# E3: does training on degraded video close the gap?

Generated tables, copied verbatim from `asl_ml.evaluate` output (`<artifacts>/eval/<model_id>/`).
Aggregate metrics only; no data, landmarks, or weights.

- Test set: the same 3,184 ASL Citizen test-split clips and 13 conditions as E2 (`docs/results/e2/`,
  where `transformer-hpl-v1` is the baseline).
- All three transformers share one architecture, seed 0, 100 epochs, best-clean-val-top-1
  checkpointing. Each is temperature-scaled on clean val, with τ picked on val for 95% precision.
  - `transformer-hpl-v1` (`configs/train_transformer.yaml`): light landmark augmentation.
  - `transformer-hpl-aug-v1` (`configs/train_transformer_aug.yaml`): ablation, heavier landmark
    augmentation only.
  - `transformer-hpl-vidaug-v1` (`configs/train_transformer_vidaug.yaml`): the same landmark
    augmentation, plus each train clip replaced with p = 0.5 by a degraded version (glasses_like,
    res360, crf36, view_mild, motion_mild).
- Train-split degradation: 19,134 of 19,150 clip-conditions extracted. 8 train clips failed in 2
  conditions each (h264 round trip returned twice the expected frames) and use only the conditions
  that exist.

## Findings (2026-11-08)

| Condition | v1 top-1 | aug top-1 | vidaug top-1 |
|---|---:|---:|---:|
| clean | 81.56 | 82.38 | 84.20 |
| view_strong | 74.21 | 70.41 | 81.50 |
| motion_strong | 77.92 | 77.61 | 83.35 |
| crf42 | 70.41 | 73.71 | 75.91 |
| glasses_like | 59.52 | 59.70 | 72.14 |

- Video-level augmentation raises `glasses_like` top-1 by 12.6 points and cuts the gap vs its own
  clean score from -22.1 to -12.1. Landmark augmentation alone does not help (-22.7).
- It also improves clean top-1 (+2.6), so it does not trade clean accuracy for robustness.
- At τ (95% val precision), vidaug answers 85.2% of clean clips at 91.1% accuracy and 71.7% of
  `glasses_like` clips at 86.4%; v1 answers 74.5% at 93.3% and 43.1% at 89.4%.
- Caveat: `glasses_like` is used both to augment training and to test (on unseen signers). The
  gain is therefore an upper estimate of real-glasses benefit. The glasses test set is the check.
