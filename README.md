# GlassSign

Isolated ASL sign recognition through Oakley Meta HSTN smart glasses: the glasses' camera streams
to an iPhone app, a laptop server recognizes one of ~250 signs from MediaPipe landmarks, and the
app speaks the result through the glasses. A CS 457 (Boise State, Fall 2026) research prototype
studying the **webcam-to-glasses domain gap**. Final deadline: 2026-12-11.

It is a research tool for short, low-stakes exchanges, **not a replacement for interpreters**.

## Start here

| If you want to… | Read |
|---|---|
| understand the goals, requirements and plan | [`docs/PRD.md`](docs/PRD.md) |
| work on models, data or evaluation | [`docs/ML_GUIDE.md`](docs/ML_GUIDE.md) |
| know the rules (data, ethics, contract, commits) | [`AGENTS.md`](AGENTS.md), also read by AI coding agents |
| run the server or ML pipeline | [`backend/README.md`](backend/README.md) |
| run the app | [`mobile/README.md`](mobile/README.md), glasses setup in [`mobile/docs/glasses-spike.md`](mobile/docs/glasses-spike.md) |
| see results | [`docs/results/`](docs/results/) (generated tables only) |

## Layout

```
contracts/openapi.yaml   app ↔ server API contract (source of truth)
docs/                    PRD, ML guide, results
backend/                 Python 3.12 + uv: FastAPI server (asl_server) and ML pipeline (asl_ml)
mobile/                  Expo / React Native app (TypeScript), iOS dev build for the glasses
scripts/                 repo helpers, Colab data-fetch notebook
```

Datasets, landmark caches, recordings and model weights are **never in this repo** (dataset
licenses forbid redistribution). Keep them in folders outside the checkout and point
`ASL_DATA_ROOT` / `ASL_ARTIFACTS_ROOT` at them.

## Quick start

Server (needs a trained model directory; see the ML guide to get one):

```bash
cd backend && uv sync
ASL_ASPECT_REF=4:3 ASL_MODEL_DIR=/path/to/artifacts/models/<model_id> \
  uv run uvicorn asl_server.main:app --host 0.0.0.0 --port 8001
```

App: `cd mobile && npm install && npx expo start --dev-client --port 8092`, then open the GlassSign
dev build (not Expo Go) and set the server address to the laptop's LAN IP and port 8001. Without
hardware, use the Android emulator or Expo web with the mock source and `npm run mock:api`.

Checks before merging: `uv run ruff check && uv run pytest` (backend), `npm run lint && npm test`
(mobile).

## Team

Jason Do (author) and an ML teammate (joined 2026-11-14). Ownership is shared for now; work on
branches and merge to `main` through pull requests.
