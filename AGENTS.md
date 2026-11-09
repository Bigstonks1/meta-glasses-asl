# AGENTS.md

Instructions for AI coding agents (Claude Code, Codex, Cursor, etc.) working in this repo. Read this file fully before making changes.

## What this project is

**GlassSign**: a solo CS 457 (Boise State, Fall 2026) research prototype. Oakley Meta HSTN glasses stream camera frames to an iPhone app. The app sends a short window of frames to a laptop server, which runs MediaPipe Holistic landmark extraction and a pose-based classifier over ~250 isolated ASL signs, and the app speaks the result through the glasses. The research question is the **webcam-to-glasses domain gap**.

- Product requirements: [`docs/PRD.md`](docs/PRD.md). Read §5 (functional requirements), §7 (architecture), and §11 (milestones) before starting a task.
- API contract: [`contracts/openapi.yaml`](contracts/openapi.yaml). **This is the source of truth.**
- Hard deadline: **2026-12-11**. Prefer the simplest thing that meets the PRD. Don't add scope.

## Repo layout

```
contracts/openapi.yaml     # mobile ↔ server contract (OpenAPI 3.1). Changed only on main.
docs/                      # PRD, original brief, results write-ups
backend/                   # Python 3.12, uv
  src/asl_server/          #   FastAPI app: routes, schemas, inference service
  src/asl_ml/              #   data prep, vocab, landmark extraction, degradation, training, eval
  configs/                 #   vocab_250.json, keypoint sets, training configs (YAML)
  tests/                   #   pytest, incl. contract tests against contracts/openapi.yaml
mobile/                    # Expo (React Native, TypeScript), dev client
  src/api/                 #   schema.d.ts (GENERATED from the contract) + typed client
  src/sources/             #   frame sources: glasses | phone_camera | mock
  src/features/            #   recognize flow, TTS, settings, telemetry
scripts/                   # repo-level helpers (worktree setup, etc.)
data/        (gitignored)  # raw datasets, landmarks, degraded video — NEVER commit
artifacts/   (gitignored)  # trained model dirs, eval outputs
```

`backend/` and `mobile/` start as placeholders. Scaffold them according to this layout when you start the corresponding workstream.

## Parallel workflow: git worktrees

Backend and mobile are built in parallel, in separate worktrees. Each worktree gets its own agent.

| Worktree path (sibling of this repo) | Branch | Owns | Must not touch |
|---|---|---|---|
| `meta-glasses-asl/` (this checkout) | `main` | `contracts/`, `docs/`, `AGENTS.md`, `CLAUDE.md`, `scripts/`, integration and merges | — |
| `meta-glasses-asl-backend/` | `feat/backend` | `backend/**` | `mobile/**`, `contracts/**` |
| `meta-glasses-asl-mobile/` | `feat/mobile` | `mobile/**` | `backend/**`, `contracts/**` |

Create them with `bash scripts/setup-worktrees.sh` (safe to re-run).

Rules:
1. **Stay inside your ownership area.** If you need a change elsewhere, stop and write it down as a request (see "Contract changes") instead of editing.
2. **Sync often:** `git fetch && git merge main` (or `git rebase main`) in your worktree at the start of every session and after any contract change.
3. **Merging back:** from the `main` worktree, `git merge --no-ff feat/backend` (or `feat/mobile`) once tests pass. Small, frequent merges beat a big merge at the end.
4. Optional third workstream: if ML training and serving need to run in parallel, add a `feat/ml` worktree that owns `backend/src/asl_ml/**` and `backend/configs/**`, with `feat/backend` owning `backend/src/asl_server/**`. The interface between them is the **model artifact** (below).

## The API contract (contract-first)

`contracts/openapi.yaml` defines every endpoint and payload between the app and the server. Neither side invents fields.

**Backend obligations**
- Pydantic models and FastAPI routes must match the spec exactly (names, types, required fields, enums, status codes).
- Keep a contract test in `backend/tests/` that validates real responses against `contracts/openapi.yaml` (e.g., `schemathesis` or `openapi-core`). It must pass before merging.
- Endpoints tagged `stretch` may return `501` with an `Error` body until implemented.

**Mobile obligations**
- Generate types from the spec and never hand-edit them:
  `npx openapi-typescript ../contracts/openapi.yaml -o src/api/schema.d.ts`
- Call the API only through the typed client (`openapi-fetch`) in `src/api/`.
- Without a running backend, develop against the Prism mock on port 4010: `npm run mock:api` (from `mobile/`). Prism can't validate multipart bodies, so this script mocks a copy of the contract in which only the `FramesRequest` schema is loosened. Every other request and response is still validated. A plain `npx @stoplight/prism-cli mock contracts/openapi.yaml -p 4010` returns 400 on `/v1/recognize/frames`.

**Contract changes**
1. Only on `main`, in a commit by itself, message prefix `contract:`. Bump `info.version` (minor for additive changes, major for breaking ones).
2. Additive changes (new optional field, new endpoint) are preferred. Breaking changes need the author's approval.
3. After the commit, both worktrees merge `main`. Mobile regenerates `schema.d.ts`, and the backend updates models and contract tests.
4. An agent in a feature worktree that needs a contract change **stops and reports** the proposed diff to the user rather than editing `contracts/`.

## Model artifact (training ↔ serving interface)

The server loads the directory in `ASL_MODEL_DIR`:

```
artifacts/models/<model_id>/
  model.pt          # TorchScript (or model.onnx)
  labels.json       # [{"id": 0, "gloss": "THANKYOU", "english": "thank you"}, ...]  (same shape as the Gloss schema)
  config.json       # {"model_id", "architecture", "num_frames", "keypoint_set", "normalization", "confidence_threshold", "trained_at"}
```

`config.json` fields map 1:1 to the `ModelInfo` schema. The server must not hard-code any model detail that belongs in this file.

## Backend conventions

- Python **3.12** (not 3.13: MediaPipe wheel support), managed with **uv**. `uv sync`, `uv run pytest`, `uv run ruff check`, `uv run ruff format`.
- Run the server: `uv run uvicorn asl_server.main:app --host 0.0.0.0 --port 8001` (bind `0.0.0.0` so the phone can reach it; 8000 is taken by Docker/WSL on the dev laptop).
- MediaPipe: use Holistic (legacy `solutions.holistic`, pinned in `uv.lock`) so landmarks match ASL Citizen's ST-GCN and the Kaggle data. Extract the **full** Holistic output once per clip and cache it under `data/landmarks/`. Models select keypoint subsets from configs.
- Data: the `asl_ml` CLIs read `ASL_DATA_ROOT` (default `<repo>/data`) and `ASL_ARTIFACTS_ROOT` (default `<repo>/artifacts`). Keep one shared data folder outside the worktrees and point `ASL_DATA_ROOT` at it. The datasets are fetched into Google Drive with `scripts/colab/glasssign_fetch_data.ipynb`, which saves the ASL Citizen splits, a tar of the vocabulary subset's videos, and the Kaggle vocabulary files. The expected layout is in `backend/README.md`.
- Training: PyTorch, driven by a YAML config in `backend/configs/`, seeded, and writes to `artifacts/`. Use the local RTX 4060 (8 GB) for small runs and the HPC's L40S GPUs for longer ones (`backend/hpc/train.sbatch`, a SLURM template not yet tried on the cluster). Training and eval need only the cached landmarks, not the videos.
- Eval: one CLI produces top-1/top-5 tables per condition (clean, each degradation level, glasses set). Results tables come from scripts, never hand-typed.
- Always evaluate on **ASL Citizen test-split signers** (unseen in training). Never report training-signer accuracy as a headline.
- Privacy: process uploaded frames in memory, **never write raw frames to disk**. Persist landmarks only when `store_landmarks: true`.

## Mobile conventions

- Expo + **dev client** (the DAT bridge is a native module, so Expo Go won't work). TypeScript strict.
- Glasses bridge: `@chrisgocode/expo-meta-wearables-dat` (community, unaffiliated). In v2.2.0 the stream events carry **only frame metadata** to JS. Images reach JS only through `capturePhoto` (a JPEG file), so `src/sources/glasses.ts` captures photos in a loop during the window. The package is loaded as an optional native module and isn't installed until the hardware spike (`mobile/docs/glasses-spike.md`). If the photo loop is too slow (under ~4 fps), patch the wrapper to export stream frames, or write a minimal Expo native module around Meta's Swift package. Keep the native surface as small as possible.
- **Every input goes through a `FrameSource` interface** (`glasses` | `phone_camera` | `mock`) so the recognize flow is testable without hardware. `mock` replays bundled sample frames.
- TTS: `expo-speech` (on-device). Speak exactly the server's `speak_text`.
- Server URL is a runtime setting (LAN IP, hotspot, or tunnel), never hard-coded.
- Send latency telemetry (`POST /v1/telemetry/latency`) after every recognition.

**Builds: there's no Mac in this project.**
- Day-to-day: run the Android emulator on Windows (AVD `augi`) with the dev client and the `mock` source. JS changes hot-reload over Metro. Ports on the dev laptop: Expo web 8091 and Metro 8092, because 8081 is taken. Local `expo run:android` builds can hit the Windows 260-character path limit; see `mobile/README.md` for the workaround.
- Tests: Jest; Playwright on the Expo web build (`npm run test:e2e` against Prism, `npm run test:e2e:real` against the real backend); Maestro flows in `mobile/.maestro/` on the emulator.
- iPhone: `eas build --profile development --platform ios`, installed on the author's iPhone. The EAS free tier allows about **15 iOS builds/month**, so rebuild **only** when native dependencies or config change, and batch native changes. Don't trigger an EAS build without asking the user.
- The iOS Simulator is not available (it needs macOS).

## Data, licensing, and ethics (hard rules)

- **Never commit** dataset files, extracted landmarks, degraded videos, test recordings, or model weights. ASL Citizen's license is non-commercial research only and forbids redistributing the data *or modifications*. Everything lives in gitignored `data/` and `artifacts/`.
- Bundled mock frames and test fixtures must be **self-recorded or synthetic**, never frames or landmarks from ASL Citizen or Kaggle.
- **Do not use WLASL data** (scraped without consent): never download it, train on it, or tune on it. Author-approved exceptions (2026-11-08): third-party models *pre-trained* on WLASL (OpenHands ST-GCN/SL-GCN, WLASL I3D) may be run locally (1) as **evaluation-only comparison baselines**, labeled as WLASL-trained in every table, and (2) as the starting weights of **fine-tuned comparison models** trained only on ASL Citizen, labeled as WLASL-initialized in every table. Those weights and any model initialized from them stay in `artifacts/`, are never committed, are never served (`ASL_MODEL_DIR`), and never initialize a model that is.
- Glasses test recordings are a **test set only**. Never use them for training, tuning, or threshold selection.
- No recording of people without written consent. Respect the IRB gate in PRD §8.2.
- The product copy must never present the tool as a replacement for interpreters. Low-confidence results must use the fallback phrase, not a guess.
- No cloud inference or third-party upload of frames or landmarks.

## Definition of done (any task)

- Lint and tests pass in the affected package (`uv run ruff check && uv run pytest` / `npm run lint && npm test`).
- Backend changes: the contract test passes.
- Mobile changes: `schema.d.ts` is regenerated if the contract changed, and the flow works with the `mock` source.
- No secrets, data, or weights staged (`git status` before committing).
- Commits are small, imperative, and scoped: `backend: add frames endpoint`, `mobile: tts fallback`, `contract: add hands_detected_ratio`.
- If you made an assumption the PRD doesn't cover, write it in your summary to the user. Don't bury it.
