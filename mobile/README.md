# mobile

Expo (React Native, TypeScript) app with a dev client. iPhone + Oakley Meta HSTN for demos, Android emulator for development. Owned by the `feat/mobile` worktree. See `../AGENTS.md` (Mobile conventions) and `../docs/PRD.md` §5 and §7.

## Layout

```
src/api/        schema.d.ts (generated, never edit) + typed openapi-fetch client
src/sources/    FrameSource: glasses (DAT adapter, see docs/glasses-spike.md) | phone_camera | mock (synthetic clips)
src/features/   recognize flow, tts, settings, health, telemetry, latency trials
src/ui/         design tokens
e2e/            Playwright tests on the web build (mock source only); fixtures/models for the real-backend suite
.maestro/       Maestro flows for the Android emulator (mock source); real-backend/ needs the FastAPI server
docs/           glasses-spike.md: glasses setup, spike results and measurements
```

## Commands

| | |
|---|---|
| `npm run lint` | ESLint + `tsc --noEmit` |
| `npm test` | Jest unit tests |
| `npm run gen:api` | Regenerate `src/api/schema.d.ts` from `../contracts/openapi.yaml` |
| `npm run mock:api` | Prism mock on :4010 (see `scripts/mock-api.mjs` for the two multipart relaxations) |
| `npm run web` | Expo web build (mock source only) |
| `npm run test:e2e` | Playwright; starts the mock API (:4010) and Expo web (:8091) itself |
| `npm run test:e2e:real` | Playwright against the real FastAPI server from `../backend` (needs `uv`); starts :8001-8003 and Expo web itself. See `playwright.real.config.ts` |
| `npm run real:api` | The real server on :8001 with the backend's dev-fake model (for Maestro or manual runs) |
| `npm run android` | Local dev-client build on the emulator (`expo run:android`), never EAS |

Maestro (emulator running, mock APIs on :4010-4012, Metro on :8092):

```
npm run mock:api                                  # :4010
node scripts/mock-api.mjs 4011 low_confidence     # for .maestro/unsure.yaml
node scripts/mock-api.mjs 4012 no_hands           # for .maestro/unsure.yaml
npx expo start --dev-client --port 8092
maestro test .maestro
```

Against the real server (`npm run real:api` first): `maestro test .maestro/real-backend`.

The real server allows the Expo web origin (localhost:8091) via CORS (`ASL_CORS_ORIGINS`
on the backend), so the real-backend Playwright suite runs with normal browser security.

### Windows native build: path length

`npx expo run:android` from this worktree fails in `buildCMakeDebug` because the
react-native-safe-area-context codegen object path is longer than 260 characters
(ninja ignores `LongPathsEnabled`, and `subst` doesn't help because Node resolves
the real path). What worked: build from a short copy (e.g. `C:\gs\mobile`, after
`npm ci` and `npx expo prebuild -p android`) and add
`externalNativeBuild { cmake { buildStagingDirectory "C:/cx" } }` to the `android {}`
block of the generated `android/app/build.gradle`. Once the dev client is installed,
Metro can serve the JS from this worktree as usual.

## Server URL

A runtime setting (Settings screen), stored on the device. Defaults point at the Prism mock: `http://localhost:4010` (web/iOS) and `http://10.0.2.2:4010` (Android emulator). For the real server use the laptop's LAN address, e.g. `http://192.168.1.20:8001`.

## Recognition on the phone

With **Settings → Landmarks computed on → Phone landmarks**, the **Recognition** setting picks who
recognizes a push window: the laptop, or a sign classifier on the phone: the served model (fp32 or
int8), the model trained on webcam video only (`webcam`), or the Kaggle ISLR 1st model (`kaggle`). The
classifier is trained on ASL Citizen data, so it is never committed or uploaded to EAS. To install it:

1. Export it once (`docs/results/onnx_export/README.md`).
2. Copy each variant into the app: from `backend/`, run
   `uv run --group onnx python -m asl_ml.onnx_export --model-dir <artifact> --bundle-to ../mobile/assets/models/classifier/<variant>`.
   The variants are `fp32`, `int8`, `webcam` and `kaggle`.
3. Reload the app. The dev client gets the model from Metro.

Until then, `npm run fetch:models` writes placeholders, and the app says that the model is missing.
Always listening and test-set recording still use the laptop.

## Phone camera

expo-camera has no JS frame stream, so the source takes stills back to back, capped
at 15 fps, and downsizes each one while the window is still open. `t_ms` and `fps` in
the request are measured. On the "augi" emulator: ~12 fps, 31 frames per 2.5 s window,
about 0.55 s from sign end to speech against a local server. Expect fewer fps on a phone.

The debug line under each result shows sign-end-to-speech time, server stage timings,
the network remainder and the capture rate.

## Latency trials (PRD O3)

Trials (top right) runs the N >= 50 study: pick the network (Wi-Fi, hotspot, tunnel;
saved in settings and sent as `LatencyReport.network` with every recognition), then one
tap per trial. The window closes on its own after 2.5 s, or tap again at sign end. The
screen keeps the running median and p90 of `tts_start - capture_end` (nearest-rank p90)
and the median server stages. Only trials where speech started count toward N. Each
batch has its own `session_id`, so its rows can be pulled from the server's telemetry
log. Share CSV opens the system share sheet (React Native `Share`, no native
dependency); where that isn't available the CSV is shown to copy. The batch lives in
memory until "New session" or an app restart; the server log is the durable record.

## Always listening (FR12)

The "Always listening" switch on the Recognize screen is off on every launch (never stored).
While on, the source streams continuously (`FrameSource.startStream`), and
`src/features/stream/streamController.ts` sends the frames gathered every
`recommended_chunk_ms` as one chunk to a server session, speaks each returned segment in
order (queued, never overlapping) and posts `mode: 'stream'` telemetry per segment. It stops
on toggle off, the app leaving the foreground (unsent frames dropped), a 404 (session
expired), an error, or after the shorter of the server's `max_session_s` and 120 s; the
session is always DELETEd. Listen is disabled meanwhile. Glasses: the camera stays attached
with frame export on for the whole session; temp JPEGs are deleted after upload.

## Robustness

- One request at a time: taps while frames are being sent or speech is starting are ignored.
- The recognize request times out after 20 s with a message and a Try again button; a
  failed request re-checks server health so the header shows "Can't reach server".
- If the app leaves the foreground during a capture window, the window is cancelled and
  nothing is sent.

## Mock frames

`assets/mock-frames/` are synthetic abstract shapes made by `scripts/make_mock_frames.py`;
`assets/mock-frames-dark/` is the same scene at near-black brightness ("Lens covered" in
Settings), which the server reports as `no_hands`. Never replace them with dataset frames
or recordings of people.
