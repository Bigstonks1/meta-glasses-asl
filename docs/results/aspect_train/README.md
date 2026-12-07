# Aspect-correct training and a portrait glasses condition (B, 2026-12-05)

The `.md` tables in this folder are copied verbatim from `asl_ml.evaluate` (`<model_id>.md`) and
`asl_ml.selective` (`<model_id>.selective.md`). They contain aggregate metrics only.

## Question

The glasses send portrait frames (360×640). Does training on portrait-framed degraded video
(`glasses_like_portrait`), and on random frame shapes and 3D camera angles, make the model
robust to the frame shape? And does the server's `ASL_ASPECT_REF=4:3` correction still matter?

## What was run

1. Degrade: `glasses_like_portrait` (= `glasses_like`, but the frame is padded to 9:16 before the
   viewpoint warp, zoom 1.06–1.78 so the shoulders fill about the same share of the width as in
   the author's HSTN calibration clip) for train, val and test; `glasses_like` for val.
   8 of 7,957 clips failed (h264 round trip returned twice the frame count) and are left out.
2. Train, seed 0, 100 epochs, selection on clean val:
   - `transformer-hpl-vidaug-portrait-v1`: the vidaug recipe with `glasses_like_portrait` added
     to the video alternates, and gaps between detections interpolated (`fill: interpolate`).
     Portrait caches get the 4:3 geometry (`aspect_ref: "4:3"`), as the server does.
   - `transformer-hpl-vidaug-aspect-v1`: the same, plus random y scale (log-uniform, 1/1.25 to
     1.25) and 3D camera rotation (yaw ±25°, pitch ±20°, from MediaPipe z).
3. Temperature scaling on clean val (`asl_ml.calibrate`; T = 0.740 portrait, 0.777 aspect).
4. Test split (3,184 clips, 11 unseen signers), against `transformer-hpl-vidaug-v1`:
   `clean`, `glasses_like`, `glasses_like_portrait` without correction, and the same with
   `aspect=4:3` (what the server does).
5. τ at 95% precision chosen on three val conditions together (clean, `glasses_like`,
   `glasses_like_portrait` with 4:3): τ must hold on the worst one.

```bash
uv run python -m asl_ml.evaluate --model-dir $M/<id> --select-threshold 0.95 \
    --condition clean=$L/clean --condition glasses_like=$L/glasses_like \
    --condition glasses_like_portrait=$L/glasses_like_portrait \
    --condition glasses_like_portrait_4x3=$L/glasses_like_portrait,aspect=4:3
uv run python -m asl_ml.selective --model-dir $M/<id> --target 0.95 \
    --val clean=$L/clean --val glasses_like=$L/glasses_like \
    --val glasses_like_portrait_4x3=$L/glasses_like_portrait,aspect=4:3 <same --condition list>
```

## Results (test top-1, %, 95% CI in the tables)

| Model | clean | glasses_like | portrait, no correction | portrait, 4:3 correction |
|---|---:|---:|---:|---:|
| `transformer-hpl-vidaug-v1` | 84.20 | 72.14 | 40.92 | **77.17** |
| `transformer-hpl-vidaug-portrait-v1` | 84.36 | 71.98 | 44.13 | 77.07 |
| `transformer-hpl-vidaug-aspect-v1` | 80.21 | 65.36 | 57.66 | 71.33 |
| `kaggle-islr-1st-ft-vidaug-v1` (comparison only) | 90.23 | 75.19 | 82.51 | 82.51 |

1. **The server's aspect correction is the fix.** On portrait input it adds 36 points for
   vidaug-v1 (40.9 → 77.2). Keep `ASL_ASPECT_REF=4:3`.
2. **Portrait training adds nothing** once the server corrects: vidaug-portrait-v1 is within the
   CIs of vidaug-v1 on clean, `glasses_like` and corrected portrait. Only uncorrected portrait
   input gains (+3.2 points).
3. **Shape and view augmentation trades accuracy for shape robustness.** Without correction it is
   the best (+16.7 over vidaug-v1), but with correction it is 5.8 points worse, and 4.0 worse on
   clean. Because the server corrects, it is not worth serving.
4. **A τ chosen on the glasses-like val sets holds on test.** For vidaug-v1, MSP with the
   signer-robust rule gives τ = 0.9530: test precision 96.6% clean, 95.1% `glasses_like`, 96.8%
   portrait with correction (coverage 61%, 44%, 51%). τ chosen on clean val only (0.6739) gives
   86.4% precision on `glasses_like`, far below the target.

5. **Kaggle-ISLR-1st does not see frame shape at all.** Its published preprocessing standardizes
   x and y each by its own spread over the clip, which cancels any y-only scale, so the 4:3
   correction changes nothing (identical results). It is the best model on portrait input
   (82.5, +5.3 over vidaug-v1 corrected). With τ chosen the same way (MSP, signer-robust, 0.9157)
   it keeps ≥ 95% test precision on clean, `glasses_like` and portrait at 78%, 55% and 65%
   coverage, against 61%, 44% and 51% for vidaug-v1. It stays comparison-only: serving it needs
   its variable-length input in the server and the Kaggle data-terms check (PRD Q5).
   Added 2026-12-06 with the same commands.

## Limits

- `glasses_like` and `glasses_like_portrait` are simulations; they are not comparable with each
  other in difficulty (different framing), only each model against the others.
- One seed per model.
- Real glasses frames are still to be scored (the glasses test set, PRD §8.2).
