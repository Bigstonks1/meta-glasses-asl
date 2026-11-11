# Comparison retrains: external architectures trained on our data

Each external baseline architecture is retrained on the ASL Citizen train split, with the same
video augmentation as `transformer-hpl-vidaug-v1` (E3), both from scratch and fine-tuned from its
released weights. It is then compared with that model on the same test clips. Aggregate metrics only; no data,
landmarks, or weights.

Tables in this folder are copied verbatim from `asl_ml.retrain_compare`
(`<artifacts>/eval/retrain-comparison/`):

- `summary.md`: every run, clean and `glasses_like`.
- `<run>.md`: one run, with its top-5 difference and a check that the recomputed top-1 matches the
  run's own `eval/<run>/results.csv`.

Setup, shared by every run:

- **Data.** ASL Citizen train split, 250-sign vocabulary (3,830 clips). Video augmentation as in E3
  (p 0.5 over `glasses_like`, `res360`, `crf36`, `view_mild`, `motion_mild`). Landmark models also
  get the config's landmark augmentation.
- **Recipe.** Our recipe, not the papers': AdamW, cosine schedule, label smoothing. Fine-tunes train
  the whole network with the backbone at 0.1× the learning rate. Kaggle's Ranger/AWP/300-epoch
  recipe is not reproduced.
- **Epochs.** 100 for landmark models and 12 for I3D.
- **Test set.** ASL Citizen test split (11 unseen signers, 3,184 clips), clean and `glasses_like`.
  Differences are ext − ours with a paired bootstrap 95% CI (1,000 clip-level resamples).
- **τ.** Picked on clean val for 95% precision, never on test.
- **Serving.** Every run is comparison-only. `config.json` sets `comparison_only: true`, and
  `asl_server` refuses to load these models.

| Run | Starting weights | Input |
|---|---|---|
| `asl-citizen-stgcn-{scratch,ft}` | ASL Citizen ST-GCN release (trained on the same train split) | landmarks |
| `openhands-stgcn-scratch`, `openhands-stgcn-wlasl-ft` | OpenHands ST-GCN release, **WLASL-initialized** | landmarks |
| `kaggle-islr-1st-{scratch,ft}` | Kaggle ISLR 1st-place release (Google ISLR, consented), ensemble member 0 only | landmarks |
| `openhands-slgcn-scratch-e100` | none (scratch only) | landmarks |
| `i3d-{scratch,ft}` | ASL Citizen I3D release | video |
| `i3d-wlasl-ft` | WLASL I3D release, **WLASL-initialized** | video |

WLASL-initialized runs are trained only on ASL Citizen, under the fine-tuning exception in `AGENTS.md`.

## Findings (2026-11-10), top-1 %, paired CI vs `transformer-hpl-vidaug-v1`

| Run | Clean: ext − ours | `glasses_like`: ext − ours |
|---|---:|---:|
| `kaggle-islr-1st-ft` | +6.03 (+4.62 to +7.41) | **+3.05 (+1.35 to +4.55)** |
| `kaggle-islr-1st-scratch` | +1.73 (+0.47 to +2.95) | −0.53 (−2.14 to +0.91) |
| `asl-citizen-stgcn-ft` | +1.54 (+0.22 to +2.89) | −7.54 (−9.23 to −5.90) |
| `i3d-ft` | +0.47 (−1.07 to +1.98) | −21.07 (−23.18 to −18.81) |
| `openhands-slgcn-scratch-e100` | −1.57 (−3.02 to −0.25) | −8.54 (−10.24 to −6.85) |
| `i3d-wlasl-ft` [WLASL-initialized] | −2.67 (−4.27 to −1.13) | −18.50 (−20.60 to −16.55) |
| `asl-citizen-stgcn-scratch` | −11.02 (−12.50 to −9.58) | −16.30 (−18.00 to −14.45) |
| `openhands-stgcn-scratch` | −11.81 (−13.41 to −10.11) | −20.63 (−22.39 to −18.88) |
| `openhands-stgcn-wlasl-ft` [WLASL-initialized] | −17.27 (−18.94 to −15.48) | −30.78 (−32.69 to −28.77) |
| `i3d-scratch` (did not learn) | −83.42 (−84.74 to −82.10) | −71.58 (−73.18 to −70.07) |

- **Only `kaggle-islr-1st-ft` beats ours on `glasses_like`.** It is also the best run on clean
  (90.23 vs 84.20). It starts from weights trained on a much larger consented dataset, so this is
  a pretraining advantage, not an architecture-only comparison.
- **From scratch, Kaggle's architecture ties ours on `glasses_like`** (71.61 vs 72.14; the paired CI
  includes 0) and is slightly ahead on clean. It is the only from-scratch architecture that matches
  ours on `glasses_like`.
- **Retrained with the same augmentation, ours keeps the most accuracy under `glasses_like`.** Every
  other run that learned, apart from the two Kaggle ones, is 7.5 to 31 points below it there, including runs that
  match or beat it on clean.
- **The video model is the least robust.** `i3d-ft` ties ours on clean but is 21 points lower on
  `glasses_like` (84.67 → 51.07). Video augmentation still helped it, compared with the released
  I3D's 27.58 on `glasses_like` (`docs/results/baselines/`).
- **WLASL initialization did not help ST-GCN.** `openhands-stgcn-wlasl-ft` is below
  `openhands-stgcn-scratch` on both conditions (66.93 vs 72.39 clean, 41.36 vs 51.51
  `glasses_like`). That comparison is not paired-tested, and the cause was not investigated.
- **OpenHands ST-GCN trained on ASL Citizen reaches 72.39 on clean.** The WLASL-trained release
  reached 28.32 on its 222 shared signs (`docs/results/baselines/`, a different sign set), so the earlier low score is not explained by the
  architecture or our landmark input alone.

## Caveats

- **Excluded runs.** Both 30-epoch SL-GCN runs (`openhands-slgcn-scratch`,
  `openhands-slgcn-wlasl-ft`) are left out as under-trained. The SL-GCN scratch run was redone at
  100 epochs (`-e100`). The WLASL-initialized SL-GCN was not, so this folder has **no fine-tuned
  SL-GCN**.
- **`i3d-scratch` never learned.** Its train loss stayed at ln 250 for all 12 epochs. `i3d-ft`, which
  uses the same training path, reached 87.9% val after one epoch, so the shared pipeline works.
  The scratch-specific settings (initialization, learning rate) were not checked. Its row shows
  that I3D did not learn from scratch under these settings, not that it cannot. Its recomputed
  top-1 differs from `results.csv` by one clip per condition (0.79 vs 0.75, 0.57 vs 0.53), likely
  near-ties in near-uniform outputs flipping. The tables use the recomputed values.
- **Not like-for-like starting points.** ASL Citizen releases were trained on this same train split,
  Kaggle on Google ISLR (220 of our 250 signs), and WLASL on WLASL. Fine-tuned rows compare
  pretraining as much as architecture.
- **`glasses_like` is simulated.** The ranking on real glasses recordings may differ. The serving
  model is chosen only after that evaluation, and all candidates will be reported.
- **Batching.**
  - OpenHands ST-GCN and SL-GCN use length-grouped batches capped at 14,400 / 4,800 frames, so no
    clip is truncated.
  - This produces occasional batches of 1 or 2 clips: about 0.9 per epoch for SL-GCN and almost
    never for ST-GCN.
  - SL-GCN's vendored DropGraph returns its input unchanged when a whole clip is masked; it
    previously divided by zero.
  - I3D loader settings (4 workers, eval batch 6) were lowered for memory. Eval outputs do not
    depend on them.
- **Missing augmentation for 8 clips.** Eight low-frame-rate training clips (about 13 fps) have no
  `crf36` or `glasses_like` version, because the H.264 round trip doubled their frame count. Every
  model skips those pairs the same way.
- **CI precision.** CIs here can differ from a run's own `results.csv` by about 0.1–0.2 points,
  because the resampling order differs. Point estimates are identical.

Reproduce (from `backend/`, with `ASL_DATA_ROOT` / `ASL_ARTIFACTS_ROOT` set):

```
RUNS=<run-id> PYTHON=<baselines venv python> bash scripts/run_retrain.sh   # omit RUNS for all
python -m asl_ml.retrain_compare --exclude openhands-slgcn-scratch-vidaug-v1 \
    --exclude openhands-slgcn-wlasl-ft-vidaug-v1                  # add --recompute to redo inference
```
