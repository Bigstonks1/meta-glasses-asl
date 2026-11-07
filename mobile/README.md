# mobile

Expo (React Native, TypeScript) app with a dev client. iPhone + Oakley Meta HSTN for demos, Android emulator for development. Owned by the `feat/mobile` worktree. See `../AGENTS.md` (Mobile conventions) and `../docs/PRD.md` §5 and §7.

## Layout

```
src/api/        schema.d.ts (generated, never edit) + typed openapi-fetch client
src/sources/    FrameSource: glasses (placeholder seam) | phone_camera | mock (synthetic frames)
src/features/   recognize flow, tts, settings, health, telemetry
src/ui/         design tokens
e2e/            Playwright tests on the web build (mock source only)
.maestro/       Maestro flows for the Android emulator (mock source)
```

## Commands

| | |
|---|---|
| `npm run lint` | ESLint + `tsc --noEmit` |
| `npm test` | Jest unit tests |
| `npm run gen:api` | Regenerate `src/api/schema.d.ts` from `../contracts/openapi.yaml` |
| `npm run mock:api` | Prism mock on :4010 (see `scripts/mock-api.mjs` for the one multipart relaxation) |
| `npm run web` | Expo web build (mock source only) |
| `npm run test:e2e` | Playwright; starts the mock API (:4010) and Expo web (:8091) itself |
| `npm run android` | Local dev-client build on the emulator (`expo run:android`), never EAS |

Maestro (emulator running, mock API on :4010, Metro on :8092):

```
npx expo start --dev-client --port 8092
maestro test .maestro
```

## Server URL

A runtime setting (Settings screen), stored on the device. Defaults point at the Prism mock: `http://localhost:4010` (web/iOS) and `http://10.0.2.2:4010` (Android emulator). For the real server use the laptop's LAN address, e.g. `http://192.168.1.20:8001`.

## Mock frames

`assets/mock-frames/` are synthetic abstract shapes made by `scripts/make_mock_frames.py`. Never replace them with dataset frames or recordings of people.
