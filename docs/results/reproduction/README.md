# Independent reproduction of E2/E3 (2026-12-10)

An independent re-run of the E2/E3 evaluation (`docs/results/e2/transformer-hpl-v1.md`,
`docs/results/e3/transformer-hpl-vidaug-v1.md`) on a second machine, by the ML teammate.
Generated tables, copied verbatim from `asl_ml.evaluate` output. Aggregate metrics only; no data,
landmarks, or weights.

- Code: `main` at `56bc692`, unchanged.
- Machine: Windows 11, Python 3.12.10, torch 2.9.1+cu126. CUDA was not available in the shell
  that ran the evaluation, so `--device auto` ran on the **CPU** (the E2/E3 tables were made on a
  GPU).
- Inputs: the same model directories (`transformer-hpl-v1`, `transformer-hpl-vidaug-v1`), the
  author's shared ASL Citizen landmarks, and the teammate's own copy of the official splits.
  Test set: 3,184 test-split clips (unseen signers).

## Commands

From `backend/`, with `ASL_DATA_ROOT` and `ASL_ARTIFACTS_ROOT` set, output to a scratch folder
(not `$ASL_ARTIFACTS_ROOT/eval`):

```
uv run python -m asl_ml.evaluate --model-dir "$ASL_ARTIFACTS_ROOT/models/<model_id>" \
  --condition clean=landmarks/asl_citizen/clean --degradations --out <scratch>/<model_id>
```

`<scratch>/<model_id>/results.md` was copied here as `<model_id>.md` (LF line endings). Top-1 and
top-5 per condition were then compared with the committed E2/E3 tables by a script, not by eye.

## Result

All 13 conditions match, with the same n (3,184) in each. Largest absolute difference (script output):

| Model | vs | Largest top-1 diff | Largest top-5 diff |
|---|---|---:|---:|
| `transformer-hpl-v1` | `e2/transformer-hpl-v1.md` | 0.04 | 0.04 |
| `transformer-hpl-vidaug-v1` | `e3/transformer-hpl-vidaug-v1.md` | 0.06 | 0.03 |

All differences are within the 0.2-point tolerance set before the run; most are exactly 0.

## Notes

- Why small differences can happen: CPU vs GPU and library-version differences in floating point
  can flip a few near-tied predictions (0.03 points = 1 clip of 3,184). The bootstrap CIs are
  seeded, so they do not add run-to-run noise.
- The coverage and accuracy-at-τ columns use τ from the local `config.json`: 0.8103 for v1 and
  0.6739 for vidaug, the same τ as the E2/E3 tables. That is **not** the served τ 0.9530 for
  vidaug (`docs/results/aspect_train/`), so those columns don't describe the served setting.
- `res720` and `res480` are in `configs/degradations.yaml` but their landmarks aren't in this
  machine's data, so `--degradations` skipped them (as in the committed E2/E3 tables).
- These tables have a `Hands` column that the E2/E3 tables lack; `evaluate` gained it after E2/E3.
- No hand-typed numbers in tables: the per-model tables are script output, and the summary table
  above copies the comparison script's printed maxima.
