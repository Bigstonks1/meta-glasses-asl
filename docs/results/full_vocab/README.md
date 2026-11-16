# Full vocabulary: all 2,731 ASL Citizen signs

Decision: PRD decision log, 2026-11-15. The 250-sign model (`transformer-hpl-v1`) stays the
headline for E1–E4; this model is reported alongside it.

## What was run

1. Landmarks for all 83,399 clips (train 40,154 / val 10,304 / test 32,941), 0 failures:
   `uv run python -m asl_ml.fetch_full --workers 8` (range-reads each clip from the ASL Citizen
   zip, extracts full Holistic landmarks with `frame_size`, deletes the video; ~21 h on the laptop).
2. Vocabulary: `uv run python -m asl_ml.vocab --all` → `backend/configs/vocab_full.json` (one class
   per ASL Citizen gloss; variants such as SAIL1/SAIL2 are separate classes).
3. Training: `uv run python -m asl_ml.train --config configs/train_transformer_full.yaml`. Same
   recipe as `transformer-hpl-v1` (hands + pose + lips, 64 frames, 100 epochs, seed 0); only the
   vocabulary differs. Best val top-1 0.7245 at epoch 97. ~270 s/epoch on the RTX 4060 (GPU mostly
   idle: input-bound, not yet investigated).
4. Calibration on val: `asl_ml.calibrate` (T = 0.771; val ECE 0.124 → 0.073).
5. τ on val for 95% precision, then one test evaluation:
   `asl_ml.evaluate --condition clean=landmarks/asl_citizen/clean --select-threshold 0.95
   --write-threshold` → [`eval_full.md`](eval_full.md).
6. Comparison with the 250-sign model on the 250 signs' test clips:
   `asl_ml.vocab_compare --small .../transformer-hpl-v1 --full .../transformer-hpl-full-v1`
   → [`compare_250.md`](compare_250.md).

All selection (checkpoint, T, τ) used val only. Test signers are unseen in training.

## Results (tables are the script outputs linked above)

- **All 2,731 signs, test signers:** top-1 63.80% (95% CI 63.28–64.33), top-5 84.11%. At τ
  (95% val precision) the model answers on only **25.1%** of test clips (93.4% accurate there);
  the rest get the fallback phrase.
- **On the 250 signs' test clips (n = 3,184):**
  - `full_restricted` (full model, scored over the same 250 signs): top-1 **+1.54 points** vs v1
    (CI +0.25 to +2.83). Training on 2,481 extra signs did not hurt, and slightly helped, the
    250-way task.
  - `full_open` (its own 2,731-way output, i.e. what a wearer would get if it were served):
    top-1 **−16.05 points** vs v1 (CI −17.78 to −14.45). The cost of a 10× larger vocabulary is
    confusion with signs outside the 250, not a worse model.

## Caveats

- The comparison is on ASL Citizen webcam clips only. Nothing here is measured on the glasses.
- Not aspect-corrected in training (same as v1): ASL Citizen clips are mostly 640×480; 9.7% of
  test clips are 960×540.
- No video-level augmentation (the E3 degraded caches exist only for the 250 signs), so this
  compares with v1, not with `transformer-hpl-vidaug-v1`.
- English names in `vocab_full.json` outside the 250 are auto-generated from glosses (e.g.
  `lickenvelope`, `1dollar`) and need review before the model is served.
- Serving it is part of PRD Q7. Its low coverage at 95% precision means far more fallback replies.
