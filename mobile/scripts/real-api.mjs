// Starts the real FastAPI server from ../backend for the real-backend e2e tests.
//
//   node scripts/real-api.mjs <port> <model dir> [api key]
//
// <model dir> is relative to mobile/ (e.g. e2e/fixtures/models/always-confident) or
// absolute. Telemetry goes to mobile/.mock/ so test runs never touch ../data/.
// Set ASL_LANDMARKS=holistic to run real MediaPipe instead of the stub extractor.
import { spawn } from 'node:child_process';
import { dirname, join, resolve } from 'node:path';
import { fileURLToPath } from 'node:url';

const root = join(dirname(fileURLToPath(import.meta.url)), '..');
const [port = '8001', modelDir = '../backend/tests/fixtures/models/dev-fake', apiKey] = process.argv.slice(2);

const env = {
  ...process.env,
  ASL_MODEL_DIR: resolve(root, modelDir),
  ASL_TELEMETRY_LOG: join(root, '.mock', `latency-${port}.jsonl`),
  // The synthetic mock frames hold no real hands, so MediaPipe (the server default)
  // would answer no_hands for everything. The stub extractor treats any non-black
  // frame as hands, which keeps recognized / low_confidence / no_hands deterministic.
  ASL_LANDMARKS: process.env.ASL_LANDMARKS ?? 'stub',
};
if (apiKey) env.ASL_API_KEY = apiKey;
else delete env.ASL_API_KEY;

const child = spawn(
  'uv',
  ['run', 'uvicorn', 'asl_server.main:app', '--host', '0.0.0.0', '--port', port],
  { cwd: join(root, '..', 'backend'), env, stdio: 'inherit', shell: process.platform === 'win32' },
);
for (const signal of ['SIGINT', 'SIGTERM']) process.on(signal, () => child.kill(signal));
child.on('exit', (code) => process.exit(code ?? 0));
