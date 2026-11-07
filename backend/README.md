# backend

FastAPI inference server (`src/asl_server/`) + ML pipeline (`src/asl_ml/`, not built yet). Python 3.12 via uv.
Implements `../contracts/openapi.yaml` v1.1.0. See `../AGENTS.md` (Backend conventions).

Current state (W1): every endpoint is served, but landmark extraction is a stub
(`StubLandmarkExtractor`: near-black frames = "no hands") and predictions come from a
deterministic `FakeClassifier`. Both sit behind interfaces in `src/asl_server/inference.py`.

## Run the server

```bash
cd backend
uv sync
ASL_MODEL_DIR=tests/fixtures/models/dev-fake uv run uvicorn asl_server.main:app --host 0.0.0.0 --port 8001
```

| Env var | Meaning |
|---|---|
| `ASL_MODEL_DIR` | Model artifact dir (`labels.json` + `config.json`). Unset: `/v1/health` reports `degraded`, model/recognize endpoints return 503 `model_not_loaded`. |
| `ASL_API_KEY` | If set, every request needs a matching `X-API-Key` header (else 401 `unauthorized`). |
| `ASL_TELEMETRY_LOG` | JSONL file for `POST /v1/telemetry/latency`. Default: `<repo>/data/telemetry/latency.jsonl` (gitignored). |

`tests/fixtures/models/dev-fake/` is a made-up 6-gloss artifact for development (not dataset-derived).
Uploaded frames are decoded in memory only and never written to disk.

## Tests and lint

```bash
uv run ruff check && uv run ruff format --check && uv run pytest
```

`tests/test_contract.py` validates real responses for every operation against `../contracts/openapi.yaml` (openapi-core).

## Postman

`postman/glasssign.postman_collection.json` (one request per endpoint plus negative cases, with `pm.test`
assertions) and `postman/local.postman_environment.json` (`baseUrl`, optional secret `apiKey`).
Frame requests upload synthetic solid-color JPEGs from `postman/frames/`.

With the server running:

```bash
npm install -g postman-cli   # once
cd backend/postman
postman collection run glasssign.postman_collection.json -e local.postman_environment.json --working-dir .
```

The `Bad API key (401)` request is skipped in that run. To exercise it, start the server with a key and
pass the same key to the run (every other request then sends it via the collection's API-key auth):

```bash
ASL_API_KEY=devkey ASL_MODEL_DIR=tests/fixtures/models/dev-fake uv run uvicorn asl_server.main:app --host 0.0.0.0 --port 8001
postman collection run glasssign.postman_collection.json -e local.postman_environment.json --working-dir . --env-var apiKey=devkey
```

In the Postman app, set the working directory (Settings > General) to `backend/postman`, or re-select the
files in the frames requests. If `ASL_API_KEY` is set, put the same value in the environment's `apiKey`
(current value only).
