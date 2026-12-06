# Accuracy by signer group (ASL Citizen demographics)

The tables in this folder are copied verbatim from the `asl_ml.signer_groups` output
(`<artifacts>/eval/<model_id>/signer_groups.md`). They contain aggregate metrics only.

## What was run (2026-12-05)

```bash
uv run python -m asl_ml.signer_groups --model-dir $ASL_ARTIFACTS_ROOT/models/<model_id> \
    --condition clean=landmarks/asl_citizen/clean \
    --condition glasses_like=landmarks/asl_citizen/glasses_like
```

- Test split: 3,184 clips, 11 unseen signers. Groups come from ASL Citizen's released
  `demographics.csv` (gender, age, ASL level, region). All 11 test signers are Deaf.
- A group is reported only if it has at least 3 test signers. With 3 signers, the signer
  bootstrap CI is almost the range of the 3 signers' own accuracies, so read those rows as
  descriptive only.
- Skin tone is not in the released file, so the skin-tone result of Atwell et al. (EMNLP 2024)
  is not replicated here.

## Findings

| Model | Clean: female / male | `glasses_like`: female / male |
|---|---:|---:|
| `transformer-hpl-v1` | 77.13 / 86.65 | 51.62 / 68.58 |
| `transformer-hpl-vidaug-v1` | 79.66 / 89.41 | 64.43 / 80.98 |
| `kaggle-islr-1st-ft-vidaug-v1` | 88.89 / 91.77 | 71.72 / 79.16 |

- The 6 female test signers have lower top-1 than the 5 male test signers for all three models.
  The gap is larger under `glasses_like`. The Kaggle fine-tune has the smallest gap.
- Per-signer top-1 varies more than the group gap: for example 69.7 to 94.3 for
  `transformer-hpl-v1` on clean clips.
- Limit: with 6 and 5 signers, gender cannot be separated from individual signers' differences
  (signing style, framing, camera). These results show unequal accuracy across test signers;
  they do not show its cause.
