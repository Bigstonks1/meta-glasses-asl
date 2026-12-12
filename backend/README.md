# backend

FastAPI inference server (`src/asl_server/`) + ML pipeline (`src/asl_ml/`). Python 3.12 via uv.
Implements `../contracts/openapi.yaml` v1.2.0. See `../AGENTS.md` (Backend conventions).

- Landmarks: MediaPipe Holistic, legacy `mp.solutions.holistic` (`mediapipe==0.10.21`, the last
  line that ships it; needs `numpy<2`). Same code (`asl_ml.holistic`) for the server and the batch
  extractor.
- Models: PyTorch 2.9 (CUDA 12.6 wheels on Windows/Linux, CPU works too). Artifacts are
  TorchScript `model.pt` + `labels.json` + `config.json` (AGENTS.md "Model artifact").

## Run the server

```bash
cd backend
uv sync
ASL_ASPECT_REF=4:3 ASL_MODEL_DIR=../artifacts/models/<model_id> uv run uvicorn asl_server.main:app --host 0.0.0.0 --port 8001
```

| Env var | Meaning |
|---|---|
| `ASL_MODEL_DIR` | Model artifact dir. With `model.pt`: real TorchScript model (CUDA if available). Without weights (e.g. `tests/fixtures/models/dev-fake`): deterministic fake classifier. Unset: `/v1/health` reports `degraded`, model/recognize endpoints return 503 `model_not_loaded`. |
| `ASL_LANDMARKS` | `holistic` (default, real MediaPipe) or `stub` (fast fake: non-black frames "have hands"). |
| `ASL_API_KEY` | If set, every request needs a matching `X-API-Key` header (else 401 `unauthorized`). |
| `ASL_TELEMETRY_LOG` | JSONL file for `POST /v1/telemetry/latency`. Default: `<repo>/data/telemetry/latency.jsonl` (gitignored). |
| `ASL_SERVER_TIMINGS_LOG` | JSONL of per-request server stage timings keyed by `request_id` (no frames or landmarks). Default: `server_timings.jsonl` next to the telemetry log. |
| `ASL_CORS_ORIGINS` | Comma-separated browser origins allowed by CORS (no credentials). Default: Expo web dev, `http://localhost:8091,http://127.0.0.1:8091`. `*` allows any origin; empty disables CORS. Preflights are answered before the API-key check. |
| `ASL_DEBUG_VIEW` | `1` opens a dev-only OpenCV window showing what the model received for the latest frames request (see below). Off by default. |
| `ASL_LANDMARK_STORE` | Directory for the glasses test set. If set, frames requests with `store_landmarks: true` have their raw landmarks and frame size saved there (never frames or predictions). Unset: such requests are answered, not stored. |
| `ASL_STREAM_IDLE_TIMEOUT_S`, `ASL_STREAM_MAX_SESSION_S`, `ASL_STREAM_MAX_CHUNK_FRAMES`, `ASL_STREAM_CHUNK_MS` | Stream-session limits returned by `POST /v1/sessions` (defaults 10, 120, 45, 2000). |
| `ASL_SEGMENTER_CONFIG` | Segmenter YAML for stream sessions. Default `configs/segmenter.yaml`. |
| `ASL_ASPECT_REF` | Frame shape the model was trained on, e.g. `4:3`. If set, `/v1/recognize/frames` rescales landmark y so frames of any shape match it (`asl_ml.preprocess.correct_aspect`). **Set it to `4:3` for the current models** (ASL Citizen is 640×480; the glasses send portrait frames). Unset: no correction. Not applied to `/v1/recognize/landmarks`. |

The server reads `keypoint_set`, `normalization` and `num_frames` from the artifact's `config.json`;
keypoint sets are defined in `configs/keypoint_sets.yaml`. Uploaded frames are decoded in memory
only and never written to disk. The server builds one Holistic graph at startup and reuses it,
feeding a blank frame before each clip to drop tracking state (`asl_ml.holistic.WarmHolistic`);
requests are serialized on it. On the dev laptop (CPU, 30 frames of 640x480) this cut
`landmarks_ms` from ~1045 ms to ~780 ms per request, and the first request no longer pays the
~1.3 s model load. The batch extractor still uses a fresh graph per clip (the reference).

### Debug window (dev only)

To see whether a failed recognition comes from landmark detection or from the model:

```bash
ASL_DEBUG_VIEW=1 ASL_ASPECT_REF=4:3 ASL_MODEL_DIR=$ASL_ARTIFACTS_ROOT/models/transformer-hpl-vidaug-v1 \
  uv run uvicorn asl_server.main:app --host 0.0.0.0 --port 8001
```

After each `POST /v1/recognize/frames`, a window loops that request until the next one arrives:

- **Left:** the uploaded frames, replayed at `frame_timestamps_ms`, with the Holistic landmarks the
  request computed (hands green/blue, pose white, lips red), plus frame index, time, and which
  hands were detected.
- **Right:** the exact tensor the classifier got (aspect-corrected if `ASL_ASPECT_REF` is set,
  resampled to `num_frames`, normalized, missing points = 0) drawn as a skeleton in normalized
  space, auto-fit over the whole clip (so its size on screen means nothing), in sync with the left
  pane. "model not run" for `no_hands`. The left pane always shows the raw landmarks.
- **Bottom:** status, top-k with probabilities, τ, `hands_detected_ratio`, model, source, fps,
  frames received vs model frames, server stage timings.

**Always-on sessions (FR12)** switch the same window to a live stream view: the latest chunk's
frames with landmarks on the left, and on the right a rolling 12 s timeline of the segmenter:
smoothed hand speed against the motion threshold, hands in view, the rest / signing / ending state,
and each emitted segment with its top prediction (green recognized, yellow low confidence). The
bottom line shows the session, chunk count, frames and fps per chunk, and server ms per chunk.
Chunks are queued, not replaced, so the timeline has no gaps; still in memory only.

Keys: `q` closes the window (it reopens on the next request), space pauses, `r` replays. The
window runs on its own thread; the hand-off adds ~0.01 ms per request. Nothing is written to
disk: only the latest request is held in memory, replaced by the next one.

## Stream sessions (FR12, always-on listening)

`POST /v1/sessions` starts a session (201 with the limits above); the app then uploads short,
possibly overlapping chunks to `POST /v1/sessions/{id}/frames` (multipart `meta` + `frames`, like
`/v1/recognize/frames`, with per-frame `frame_timestamps_ms` on the session clock), and
`DELETE /v1/sessions/{id}` stops listening. Per chunk the server (`asl_server/stream.py`):

- decodes the JPEGs in memory, drops frames whose `t_ms` it has already seen (overlap), runs the
  shared warm Holistic graph on the rest (serialized with the other requests), applies
  `ASL_ASPECT_REF` correction, and appends the landmarks to the session's in-memory buffer;
- feeds them to the rule-based segmenter (`asl_ml/segment.py`) and classifies every segment that
  finished with the same pipeline, threshold and fallback phrase as `/v1/recognize/frames`.
  Segments with hands in < 20% of their frames are never emitted;
- returns those segments (each reported once, in the response to the chunk where it ends) plus
  `signing` and `hands_in_view` for the UI.

A repeated `seq` returns no new segments; gaps in `seq` are fine. More than `max_chunk_frames`
frames -> 413; unknown, ended or expired session -> 404 `session_not_found`; no model -> 503.
`DELETE` finalizes a sign in progress (if it is long enough) and drops the buffer. Sessions also
end after `idle_timeout_s` without a chunk or `max_session_s` in total (checked on access, and
swept on every create). The buffer keeps only what an open segment can still need (at most
`max_segment_ms` plus padding). Frames and landmarks of sessions are never written to disk;
`ASL_LANDMARK_STORE` does not apply. Chunk timings go to the server timings log with
`status: "stream"`; `POST /v1/telemetry/latency` accepts `mode` and `segment_id`.

**Segmenter** (`configs/segmenter.yaml`, all durations in ms of `t_ms`, so 14 fps glasses and
30 fps ASL Citizen use the same values): per frame, hands present (either hand) and hand speed =
mean displacement of the detected hand landmarks' x,y since the previous frame / shoulder width /
time step (shoulder widths per second), smoothed by an EMA (`smoothing_ms`). rest -> signing after
`start_ms` of motion above `motion_threshold` (segment starts `pre_pad_ms` earlier); short pauses
and brief hand loss continue the sign; it ends after `end_still_ms` of still hands or
`lost_tolerance_ms` without hands (plus `post_pad_ms`); segments shorter than `min_segment_ms`
are dropped, longer ones are cut at `max_segment_ms`. The values were tuned on the val split:

```bash
# Grid search on VAL only, write configs/segmenter.yaml, then report val and test once
uv run python -m asl_ml.segment_eval --model-dir $ASL_ARTIFACTS_ROOT/models/transformer-hpl-v1 --tune --write-config
# Another model with the committed config
uv run python -m asl_ml.segment_eval --model-dir $ASL_ARTIFACTS_ROOT/models/transformer-hpl-vidaug-v1
```

It joins 2-4 clean ASL Citizen clips of one signer into continuous sequences, scores segments
against each clip's hand span (IoU >= 0.5, one-to-one) and the gloss sequence (edit distance /
signs) against oracle segmentations, and writes `<artifacts>/eval/<model_id>/segment.md`. Results:
`../docs/results/fr12/`.

## Latency report (PRD §10.1, O3)

After live trials (the app posts telemetry after every recognition):

```bash
uv run python -m asl_server.latency --source glasses --out ../artifacts/latency.md
```

It joins the telemetry with the server timings on `request_id` and prints median/p90 of
`tts_start - capture_end` plus each client and server stage (network = round trip - server total).

## ML pipeline (once the data is downloaded)

Expected layout under `ASL_DATA_ROOT` (default `<repo>/data`, gitignored):

```
asl_citizen/splits/{train,val,test}.csv     # official signer-disjoint splits
asl_citizen/videos/*.mp4                    # only the vocab subset is needed
kaggle_islr/train.csv
kaggle_islr/sign_to_prediction_index_map.json
landmarks/asl_citizen/<condition>/*.npz     # written by asl_ml.extract (clean, later degraded)
```

Artifacts go to `ASL_ARTIFACTS_ROOT` (default `<repo>/artifacts`). Every CLI has `--help`.

```bash
cd backend
# 1. Vocabulary (Kaggle ∩ ASL Citizen, PRD §8.1) -> configs/vocab_250.json + vocab_250_review.csv.
#    Review the CSV (variant/ambiguous matches); to merge variants into one class, list them all
#    in that entry's "asl_citizen_glosses". Commit the reviewed vocab_250.json (gloss names only).
uv run python -m asl_ml.vocab
# 2. Landmarks: full Holistic output per clip, resumable, multiprocess.
uv run python -m asl_ml.extract --vocab configs/vocab_250.json --workers 8
# 3. Train (writes artifacts/models/<model_id>/). E1: both baselines; E3: augmented transformer.
uv run python -m asl_ml.train --config configs/train_stgcn.yaml
uv run python -m asl_ml.train --config configs/train_transformer.yaml
uv run python -m asl_ml.train --config configs/train_transformer_aug.yaml
# E3 video-level: also trains on degraded TRAIN-split landmarks (see the config header for the
# asl_ml.degrade --split train command that creates them)
uv run python -m asl_ml.train --config configs/train_transformer_vidaug.yaml
# 4. Evaluate on the test signers; pick tau on val for 90% precision and store it in config.json.
uv run python -m asl_ml.evaluate --model-dir ../artifacts/models/transformer-hpl-v1 \
    --condition clean=landmarks/asl_citizen/clean --select-threshold 0.90 --write-threshold
```

`evaluate` takes several `--condition NAME=LANDMARKS_DIR[,SPLIT_CSV]` (e.g. one per degradation
level, or the glasses set with its own labels CSV) and writes
`artifacts/eval/<model_id>/results.{md,csv}`: top-1/top-5 with 95% bootstrap CIs, coverage and
accuracy at τ. τ is only ever selected on the val split.

**Calibration (temperature scaling).** τ picked on val can miss its precision target on the test
signers when the scores are over-confident. `asl_ml.calibrate` fits one temperature T on the clean
val split (NLL), moves the original to `model_uncalibrated.pt`, writes `model.pt` as a TorchScript
wrapper returning `logits / T` (server, evaluate and `config.json` unchanged; top-1 unchanged), and
records T and val NLL/ECE before and after in `calibration.json`. Then re-pick τ:

```bash
uv run python -m asl_ml.calibrate --model-dir ../artifacts/models/transformer-hpl-v1   # --force refits
uv run python -m asl_ml.evaluate --model-dir ../artifacts/models/transformer-hpl-v1 \
    --condition clean=landmarks/asl_citizen/clean --select-threshold 0.90 --write-threshold
```

### Degradations (PRD §8.3, E2/E3)

`configs/degradations.yaml` defines the conditions: resolution (`res720/480/360`), H.264 CRF
(`crf23/30/36/42`), frame rate (`fps15/10`), viewpoint (`view_mild/strong`: perspective tilt as seen
from eye height plus random zoom/offset), head motion (`motion_mild/strong`), and the combined
`glasses_like` preset (placeholder values until calibrated from real DAT stream stats).
`asl_ml.degrade` decodes each clip, degrades it in memory and runs the same Holistic extraction
as `asl_ml.extract`, writing `landmarks/asl_citizen/<condition>/`. No degraded videos are stored
(add `--save-videos DIR` to look at them). Deterministic per (seed, condition, clip), resumable,
multiprocess. ffmpeg comes from PATH, else from the `imageio-ffmpeg` wheel.

```bash
# E2: degrade the TEST split (all conditions; ~14 re-extractions, run it unattended)
uv run python -m asl_ml.degrade --vocab configs/vocab_250.json --condition all --workers 8
# Spot-check first: a few clips of one condition, with videos to look at
uv run python -m asl_ml.degrade --vocab configs/vocab_250.json --condition glasses_like \
    --limit 5 --save-videos ../data/degraded_preview
# One table: clean + every degraded condition that has landmarks, with deltas vs clean
uv run python -m asl_ml.evaluate --model-dir ../artifacts/models/transformer-hpl-v1 \
    --condition clean=landmarks/asl_citizen/clean --degradations
```

Watch a running degrade job: `uv run python -m asl_ml.progress` (matplotlib window, refreshes
every 10 s: per-condition clips done / expected, mean hand-frame ratio vs clean on the same clips,
overall ETA; `--once` prints a text table).

### Glasses test set (E4)

Protocol: `../docs/glasses-test-protocol.md`. The server stores landmarks only for requests with
`store_landmarks: true` (the app's Test-set recording toggle) and only when started with
`ASL_LANDMARK_STORE=<dir>`. It writes `<request_id>.npz` (raw landmarks + `frame_size`, no frames)
and `index.jsonl` (no predictions). On the laptop:

```bash
uv run python -m asl_ml.glasses signs --n 50 --seed 0            # once: configs/glasses_signs.json
uv run python -m asl_ml.glasses record --store $ASL_DATA_ROOT/glasses/store --signer S1 --lighting bright
uv run python -m asl_ml.evaluate --model-dir ../artifacts/models/<id>     --condition glasses=glasses/store,glasses/store/labels.csv     --condition glasses_aspect=glasses/store,glasses/store/labels.csv,aspect=4:3 --reference glasses
```

### Frame-shape check

```bash
uv run python -m asl_ml.aspect_eval --model-dir ../artifacts/models/transformer-hpl-v1   # --ref 4:3
```

On the test split: accuracy per source frame size with and without `correct_aspect`, and 4:3 clips
re-distorted to portrait (`--portrait 360x640`) geometry. Writes `artifacts/eval/<model_id>/aspect.md`
and caches per-clip frame sizes in `artifacts/eval/frame_sizes.csv` (read from the first decoded
frame, as extraction saw it). `--portrait-window` adds Part D: a 9:16 window
(`--window-aspect`) cut from the `glasses_like` test landmarks, with hands dropped when more than
`--hand-out` (0.5) of their points are outside, i.e. the narrower field of view of a portrait frame.
Results: `docs/results/aspect/`.

`evaluate` adds, per condition, the change vs `clean` in percentage points with a 95% paired
bootstrap CI over the clips both conditions have (`--reference` picks another baseline).

Dry run without real data: `uv run python -m asl_ml.synthetic --out /tmp/synth` writes the same
layout with synthetic landmarks plus a tiny `train.yaml`; then
`uv run python -m asl_ml.train --config /tmp/synth/train.yaml --data-root /tmp/synth`.

### External baselines (comparison only)

`asl_ml.baselines` runs released pre-trained models locally on the same ASL Citizen test clips,
each restricted to the signs it shares with `vocab_250.json`, and runs our model
(`--ours`, default `transformer-hpl-v1`) on the same clips restricted to the same signs. They are
never used to train, initialize or tune our models. `configs/external_baselines.yaml` lists each
model's source, license and sha256; weights are downloaded on first use to
`$ASL_ARTIFACTS_ROOT/external/<name>/`. The label matches are in `configs/baselines/<name>.csv`
(generated on the first run; edit `external_label` to fix one, the file wins over the matcher).
The extra dependency (`ai-edge-litert`, for the TFLite model) is in the `baselines` group.

| Model | Input | Trained on | Shared signs | Conditions |
|---|---|---|---:|---|
| `kaggle-islr-1st` | 543 Holistic points (TFLite) | Kaggle ISLR (consented) | 220 | clean + 12 E2 |
| `asl-citizen-stgcn` | 27 pose/hand points | ASL Citizen train | 250 | clean + 12 E2 |
| `asl-citizen-i3d` | RGB video | ASL Citizen train | 250 | clean, glasses_like |
| `openhands-wlasl-stgcn` | 27 pose/hand points | **WLASL2000 (WLASL-trained)** | 222 | clean + 12 E2 |
| `openhands-wlasl-slgcn` | 27 pose/hand points | **WLASL2000 (WLASL-trained)** | 222 | clean + 12 E2 |
| `wlasl-i3d` | RGB video | **WLASL2000 (WLASL-trained)** | 222 | clean, glasses_like |

Video models decode the original clip and apply `glasses_like` in memory with the same
per-clip seed as `asl_ml.degrade` (nothing is written). Everything runs locally.

```bash
# Smoke test (one model, 50 clips, CPU)
uv run --group baselines python -m asl_ml.baselines --model kaggle-islr-1st --condition clean \
    --limit 50 --device cpu
# Everything, one model after another (see the script header for MODELS=...)
bash scripts/run_baselines.sh 2>&1 | tee "$ASL_ARTIFACTS_ROOT/baselines.log"
```

Rough laptop runtimes (idle machine, GPU): each landmark model ~0.5-1 h for 13 conditions
(~2,700-3,200 clips each; the TFLite model runs on CPU); each video model ~0.5 h clean plus
~2-2.5 h `glasses_like` (the in-memory degradation dominates). About 7-9 h in all.
`wlasl-i3d` is near chance on ASL Citizen clips in the smoke test (see the results write-up
before drawing conclusions from it).

## HPC (SLURM, Linux, L40S): template, not yet verified on the cluster

Training and eval only need the landmark cache and the split CSVs (no videos, no MediaPipe).

1. Install uv (`curl -LsSf https://astral.sh/uv/install.sh | sh`), clone the repo, and run
   `cd backend && uv sync --frozen` (pulls the CUDA 12.6 torch wheel, which supports the L40S).
2. Copy the data subset from the laptop: `rsync -a data/asl_citizen/splits data/landmarks hpc:~/asl-data/`
   (keep it in your private space: the ASL Citizen license forbids redistribution).
3. `sbatch --export=ALL,CONFIG=configs/train_transformer.yaml hpc/train.sbatch`
   (edit partition/GRES/paths at the top of `hpc/train.sbatch` first). It stages the data to
   node-local scratch, trains with `--device cuda`, and evaluates on clean plus every degraded
   condition present under `landmarks/asl_citizen/`.
4. Retrieve the artifact: `rsync -a hpc:~/meta-glasses-asl/artifacts/models/<model_id> artifacts/models/`.

Paths are all overridable (`ASL_DATA_ROOT`, `ASL_ARTIFACTS_ROOT`, `--data-root`, `--artifacts-root`).
If you run `asl_ml.extract` on the cluster and `import cv2` fails with `libGL.so.1`, load your
site's mesa/OpenGL module.

Degradation (needs the videos and MediaPipe, CPU only) can run on the laptop or on a CPU node with
`hpc/degrade.sbatch` (`CONDITIONS`, `SPLITS` env vars; see its header). Rsync the resulting
`landmarks/asl_citizen/<condition>/` dirs to the training data dir before `train.sbatch`.

## Tests and lint

```bash
uv run ruff check && uv run ruff format --check && uv run pytest   # ~20 s
uv run pytest -m "not slow"                                        # skip MediaPipe/training tests
```

`tests/test_contract.py` validates real responses for every operation against
`../contracts/openapi.yaml` (openapi-core). `tests/test_ml_pipeline.py` (marked `slow`) runs real
MediaPipe on generated video/frames and a tiny CPU training run whose artifact the server then
serves. All test data is synthetic and generated at test time; no weights are committed.

## Postman

`postman/glasssign.postman_collection.json` (one request per endpoint plus negative cases, with `pm.test`
assertions) and `postman/local.postman_environment.json` (`baseUrl`, optional secret `apiKey`).
Health and `CORS preflight (Expo web)` check the CORS headers for `webOrigin` (collection
variable, default `http://localhost:8091`); the preflight is sent without a key, as browsers do.
Frame requests upload synthetic solid-color JPEGs from `postman/frames/`. They work with any
artifact and either extractor (with real MediaPipe the solid-color frames return `no_hands`).

With the server running:

```bash
npm install -g postman-cli   # once
cd backend/postman
postman collection run glasssign.postman_collection.json -e local.postman_environment.json --working-dir .
```

Add `--env-var baseUrl=http://localhost:<port>` for a different port. The `Bad API key (401)`
request is skipped in that run. To exercise it, start the server with a key and pass the same key
to the run (every other request then sends it via the collection's API-key auth):

```bash
ASL_API_KEY=devkey ASL_MODEL_DIR=tests/fixtures/models/dev-fake uv run uvicorn asl_server.main:app --host 0.0.0.0 --port 8001
postman collection run glasssign.postman_collection.json -e local.postman_environment.json --working-dir . --env-var apiKey=devkey
```

In the Postman app, set the working directory (Settings > General) to `backend/postman`, or re-select the
files in the frames requests. If `ASL_API_KEY` is set, put the same value in the environment's `apiKey`
(current value only).
