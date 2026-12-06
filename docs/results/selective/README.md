# Selective prediction: rejection scores and signer-robust τ

The tables in this folder are copied verbatim from the `asl_ml.selective` output
(`<artifacts>/eval/<model_id>/selective.md`). They contain aggregate metrics only: no data,
landmarks or weights.

## What was run (2026-12-05)

```bash
uv run python -m asl_ml.selective --model-dir $ASL_ARTIFACTS_ROOT/models/<model_id> \
    --condition clean=landmarks/asl_citizen/clean \
    --condition glasses_like=landmarks/asl_citizen/glasses_like
```

- Models: the three models in use: `transformer-hpl-v1` (served),
  `transformer-hpl-vidaug-v1`, and `kaggle-islr-1st-ft-vidaug-v1` (comparison only, PRD Q7).
  The models are unchanged. Each model's own temperature (`asl_ml.calibrate`) is part of the
  logits.
- τ is chosen on **clean val** (949 clips, 6 signers) for 95% precision. τ is then applied once
  to the test split (3,184 clips, 11 unseen signers), clean and `glasses_like`.
- Scores: `msp` (top-1 softmax, as served), `margin` (top-1 minus top-2 probability), `pnorm`
  (MaxLogit-pNorm of the centered logits, p chosen on val by AURC), `energy` (logsumexp).
- Rules: `pooled` (as `asl_ml.evaluate`: the lowest τ whose accepted val clips reach 95%), and
  `signer_lcb` (the lowest τ whose 5% quantile of precision, over 1,000 bootstrap resamples of
  the val signers, reaches 95%).
- "Signers ok" counts the test signers whose own accepted clips reach 95% precision.
- Background: "What Does It Take to Build a Performant Selective Classifier?" (NeurIPS 2025),
  "Towards Understanding Why Label Smoothing Degrades Selective Classification" (ICLR 2025),
  and "Multi-Distribution Robust Conformal Prediction" (ICML 2026).

## Findings

- **`signer_lcb` closes part of the gap at every model.** Clean test precision with the
  served score (`msp`):

  | Model | pooled: prec. / cov. | signer_lcb: prec. / cov. |
  |---|---:|---:|
  | `transformer-hpl-v1` | 93.30 / 74.50 | **95.40** / 64.16 |
  | `transformer-hpl-vidaug-v1` | 91.08 / 85.18 | 92.40 / 81.41 |
  | `kaggle-islr-1st-ft-vidaug-v1` | 91.75 / 97.90 | 93.16 / 94.54 |

  Only `transformer-hpl-v1` reaches 95% on the test signers. The cost is about 4 to 10 points
  of coverage.
- **No other score beats `msp` reliably.** `pnorm` has the lowest val AURC for both
  transformers (for example 22.9e-3 against 23.6e-3 for v1). At the same rule it gives more
  coverage, but lower precision on the test signers and under `glasses_like`. `margin` is
  close to `msp`. `energy` is the worst by AURC. This agrees with Jaeger et al. (ICLR 2023):
  plain softmax is hard to beat. All transformers use `label_smoothing: 0.1`, but the pNorm fix
  did not turn into a precision gain here.
- **A clean-val τ does not hold under the simulated glasses shift.** At the `msp` +
  `signer_lcb` τ, `glasses_like` precision is 93.96 (v1), 88.03 (vidaug) and 85.46 (Kaggle).
  A τ that must also hold on degraded val clips needs `glasses_like` landmarks for the val
  split. That is part of the aspect-training work (B1).
- **Val is easier than test.** The Kaggle fine-tune reaches about 94% top-1 on val against
  90.2% on test, and the checkpoint was selected on val. A τ that is chosen on val inherits this
  optimism. With 6 val signers, the signer bootstrap can show only part of the signer
  variation.

## Decision needed (not applied)

The served τ in `config.json` is unchanged. To serve the `signer_lcb` τ for
`transformer-hpl-v1`, set `confidence_threshold` to 0.9209 (now 0.8103). This keeps `msp`, so the
contract does not change (`ModelInfo.confidence_threshold` is a top-1 softmax score).
