# ML guide: getting started on the model side

For anyone joining to work on recognition accuracy. Read this, then [`AGENTS.md`](../AGENTS.md)
(the rules) and [`PRD.md`](PRD.md) §8–§10 (data, models, evaluation). Updated 2026-11-14.

You are free to try other datasets, landmark extractors, keypoint sets and architectures. What
stays fixed is the ethics and evaluation discipline below, and the model-artifact interface the
server loads (which can be extended when a new model needs it).

## The system in one paragraph

Oakley Meta HSTN glasses stream camera frames to an iPhone app. When the wearer taps Listen, the
app sends a 2.5 s window of JPEG frames (~14 fps, ≤ 640 px) to a FastAPI server on a laptop. The
server runs MediaPipe Holistic on every frame (543 landmarks: face 468, hands 2 × 21, pose 33),
selects a keypoint subset, normalizes it, resamples it to a fixed length, and runs a classifier
over ~250 isolated ASL signs. The top prediction is spoken through the glasses if its score is
above a threshold τ; otherwise the app says a fallback phrase. The research question is how much
accuracy is lost going from webcam data (training) to the glasses' view (deployment), and how much
of it we can win back.

```
frames ──► asl_ml.holistic (MediaPipe) ──► Landmarks (T, 543, 3)
       ──► asl_ml.preprocess: [correct_aspect] → normalize (shoulders) → select keypoints
           → resample to num_frames → NaN→0   ──► (num_frames, K, 2)
       ──► TorchScript model.pt ──► softmax ──► top-k, τ
```

`asl_ml.preprocess` is shared by training, evaluation and the server, so a model sees exactly the
same input at train and serve time. Keep it that way: if you change preprocessing, change it there.

## Where things are

| Path | What |
|---|---|
| `backend/src/asl_ml/` | data prep, landmarks, degradation, training, evaluation (CLIs: `python -m asl_ml.<name> --help`) |
| `backend/src/asl_server/` | FastAPI server; `inference.py` is the recognition pipeline |
| `backend/configs/` | `keypoint_sets.yaml`, training configs, `degradations.yaml`, `vocab_250.json` |
| `backend/tests/` | pytest; all test data is synthetic |
| `docs/results/` | committed result tables, copied verbatim from script output |
| `contracts/openapi.yaml` | the app ↔ server API (you rarely need to touch it) |

Main ML modules:

| Module | Does |
|---|---|
| `vocab` | builds the 250-sign vocabulary (Kaggle ISLR ∩ ASL Citizen) |
| `extract` | videos → landmark cache (`.npz` per clip), resumable, multiprocess |
| `degrade` | simulated glasses degradations (resolution, CRF, fps, viewpoint, motion, `glasses_like`) → landmarks |
| `preprocess` | landmarks → model input (shared with the server); `correct_aspect` |
| `augment` | landmark-level augmentation |
| `models` | ST-GCN and the pose transformer; TorchScript export |
| `train` | YAML config → model artifact |
| `calibrate` | temperature scaling on val |
| `evaluate` | top-1/top-5 with bootstrap CIs per condition; τ selection on val |
| `aspect_eval` | frame-shape check (see below) |
| `baselines`, `retrain`, `retrain_compare`, `kaggle_islr` | external comparison models |
| `watch`, `progress`, `view` | live training charts, degrade progress, landmark viewer |

## Setup

```bash
cd backend
uv sync                      # Python 3.12 (not 3.13: MediaPipe wheels), PyTorch with CUDA 12.6
uv run pytest -m "not slow"  # quick check
```

Keep data and model outputs **outside the repo** and point the CLIs at them:

```bash
export ASL_DATA_ROOT=/path/to/glasssign-data          # datasets, landmark caches
export ASL_ARTIFACTS_ROOT=/path/to/glasssign-artifacts # models, eval outputs
```

Compute: a laptop GPU (8 GB is enough; the transformer trains in minutes to an hour) or the HPC
template in `backend/hpc/` (not yet verified on the cluster). Training and evaluation need only
the landmark cache and split CSVs, not the videos.

### Data

**ASL Citizen** (what the current models use): download it yourself and accept its license
(non-commercial research only, no redistribution of the data or modifications). The Colab notebook
`scripts/colab/glasssign_fetch_data.ipynb` fetches only the splits and the ~7.9k vocabulary clips
into your own Google Drive. Then `uv run python -m asl_ml.extract --vocab configs/vocab_250.json`
builds the landmark cache. Layout: see `backend/README.md` ("ML pipeline").

**Other datasets** are welcome. Before training on one, check that its license allows this use and
that signers consented to being recorded (scraped video does not meet this; see AGENTS.md), and
add a line to the PRD decision log (source, license, consent basis). To plug one in with the
existing tooling, produce:

- a split CSV per split with columns `Participant ID, Video file, Gloss` (signer-disjoint
  train/val/test), and
- one landmark file per clip in the cache format (`asl_ml/landmarks.py`: `xyz (T,543,3)`,
  `pose_visibility (T,33)`, `t_ms (T,)`, `fps`), e.g. by running `asl_ml.extract` on its videos.

A different landmark extractor or input type (video, other keypoints) is fine too; it then needs a
matching path in the server (see "Serving a model").

**Record each dataset's frame shape.** MediaPipe x/y are fractions of the frame's width and
height, so the frame shape distorts geometry (next section). ASL Citizen is 99.6% 640×480 (train).

## Current results (ASL Citizen test split, 11 unseen signers, 3,184 clips)

All numbers come from the generated tables in `docs/results/` (follow the links for CIs).

| Model | Clean top-1 | `glasses_like` top-1 | Source |
|---|---:|---:|---|
| ST-GCN (27 keypoints) | 73.7 | 52.5 | [e2](results/e2/) |
| `transformer-hpl-v1` (served until 2026-12-05) | 81.6 | 59.5 | [e2](results/e2/) |
| `transformer-hpl-vidaug-v1` (trained on degraded video too; **served since 2026-12-05**, τ 0.9530) | 84.2 | 72.1 | [e3](results/e3/) |
| Kaggle ISLR 1st-place architecture, fine-tuned from its Kaggle weights on our data | 90.2 | 75.2 | [retrain](results/retrain/summary.md) |

- `glasses_like` is a **simulation** (degraded ASL Citizen video), not real glasses frames.
- Kaggle-ISLR-1st fine-tuned is the strongest so far. It is labeled a comparison model for now;
  whether to serve it is an open decision (PRD Q7). Its weights come from consented Kaggle data
  under the MIT license, pending the Kaggle data-terms check (PRD Q5). WLASL-initialized runs in that table are comparison-only by rule and can never be served.
- τ picked on val for 95% precision gives ~91–93% precision on test signers: the threshold does not
  fully transfer to unseen signers ([e2 README](results/e2/README.md)).

### The frame-shape problem (found 2026-11-14)

The glasses send **portrait** frames; ASL Citizen is landscape 4:3. Because MediaPipe coordinates
are per-axis fractions, a portrait frame squashes vertical distances by ~2.4× relative to what the
models learned (for 360×640). On ASL Citizen test clips re-distorted to that geometry
([results/aspect/](results/aspect/)):

| Model | 4:3 as recorded | same clips, portrait geometry | Δ top-1 |
|---|---:|---:|---:|
| `transformer-hpl-v1` | 81.2 | 45.5 | −35.7 |
| `transformer-hpl-vidaug-v1` | 83.6 | 52.9 | −30.7 |

`preprocess.correct_aspect` rescales y to the training shape using each upload's real frame size;
the server applies it with `ASL_ASPECT_REF=4:3` (the default way to run it now). It has no free
parameter and leaves 4:3 input unchanged. On real glasses frames the model-input skeleton looks
correctly proportioned with it on. Glasses results are reported **with and without** it.
`glasses_like` and the vidaug training kept landscape geometry, so the simulated gap above
understates the real one.

**Portrait condition and aspect-aware training (2026-12-05, [results/aspect_train/](results/aspect_train/)).**
`glasses_like_portrait` pads frames to 9:16 before the glasses-like warp. Test top-1:

| Model | portrait, no correction | portrait, `aspect=4:3` |
|---|---:|---:|
| `transformer-hpl-vidaug-v1` | 40.9 | **77.2** |
| `transformer-hpl-vidaug-portrait-v1` (portrait clips in training) | 44.1 | 77.1 |
| `transformer-hpl-vidaug-aspect-v1` (+ random shape and 3D view) | 57.7 | 71.3 |

The server's correction is what matters; training on portrait clips adds nothing once it is on,
and shape/view augmentation costs 4–6 points. A τ chosen on clean + glasses-like val sets
(vidaug-v1, MSP, signer-robust: 0.9530) holds 95% precision on every test condition the server
sees.

## Rules that matter for ML work

From AGENTS.md; these are not optional:

- **Never commit** datasets, landmarks, degraded videos, recordings, or weights. They live under
  `ASL_DATA_ROOT` / `ASL_ARTIFACTS_ROOT`. Commit configs, code, and result tables.
- **Headline numbers are on test-split signers** (never seen in training). Never report
  training-signer accuracy as a headline.
- **Select on val only**: checkpoints, τ, keypoint sets, hyperparameters, augmentation choices.
  The test split is for the final number. Glasses recordings are a **test set only**: never train,
  tune, or pick thresholds on them.
- **Results tables come from scripts**, never typed by hand. Copy generated tables into
  `docs/results/<experiment>/` with a short README of what was run.
- Consented data only (no WLASL data). WLASL-pretrained weights are evaluation-only or
  comparison fine-tunes, labeled in every table, never served or used to initialize a served model.
- Seed everything; one YAML config per training run in `backend/configs/`.

## Serving a model

The server loads the directory in `ASL_MODEL_DIR` (AGENTS.md "Model artifact"): `model.pt`
(TorchScript), `labels.json`, `config.json` (`model_id`, `architecture`, `num_frames`,
`keypoint_set`, `normalization`, `confidence_threshold`, `trained_at`). Any model that takes
`(B, num_frames, K, 2)` from `preprocess` and returns logits over `labels.json` works without server
changes. A model needing other input (variable length, other features, video) needs a matching
change in `asl_ml.preprocess.model_input` (the comparison retrains use a config `input` key for
this) and `asl_server/inference.py`, in the same change, with tests.

Try a model end to end:

```bash
cd backend
ASL_ASPECT_REF=4:3 ASL_DEBUG_VIEW=1 ASL_MODEL_DIR=$ASL_ARTIFACTS_ROOT/models/<model_id> \
  uv run uvicorn asl_server.main:app --host 0.0.0.0 --port 8001
```

`ASL_DEBUG_VIEW=1` opens a window with the uploaded frames and landmarks (left) and the exact
tensor the classifier received (right). It is the fastest way to tell a detection failure from a
model failure. Without the glasses, the app's phone-camera or mock source works against the same
server.

## Backlog (rough priority; discuss before starting the big ones)

1. ~~**Aspect-correct training.**~~ Done 2026-12-05 ([results/aspect_train/](results/aspect_train/)):
   no gain while the server corrects the frame shape.
2. **Which model to serve.** vidaug beats v1 everywhere; the fine-tuned Kaggle-ISLR-1st
   architecture beats both. Decide (with the author) and export it as a servable artifact.
3. **Glasses test set evaluation.** Recording and scoring are built
   ([`glasses-test-protocol.md`](glasses-test-protocol.md)): `evaluate` takes
   `--condition glasses=glasses/store,glasses/store/labels.csv` and the same with `,aspect=4:3`.
   Recording waits for consent and the IRB gate (PRD §8.2). Freeze the model choice before
   running it.
4. **Keypoints.** We use hands + 7 pose points + 40 lip points (89). The Kaggle ISLR winner added
   4 nose and 32 eye points; full face meshes generally hurt in the literature. Ablate on val.
5. **Threshold transfer to unseen signers.** τ from val over-promises precision on test signers;
   look at per-signer calibration or other selective-prediction methods.
6. **Stretch: segmentation for always-on mode (FR12).** Motion/idle segmentation plus the isolated
   classifier, possibly a learned BIO segmenter later (PRD §17).

## Working together

- `main` is the integration branch. Work on short-lived branches (`ml/<topic>` or `feat/<topic>`),
  open a pull request, merge when lint and tests pass (`uv run ruff check && uv run pytest`).
- Commit messages: small, imperative, scoped (`ml: add eye keypoints set`, `backend: ...`).
- Write down assumptions and decisions in the PR description and, if they change the plan, in the
  PRD decision log.
- If you use an AI coding agent, point it at `AGENTS.md`.
