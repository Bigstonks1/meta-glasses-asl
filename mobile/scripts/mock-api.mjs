// Starts the Prism mock of contracts/openapi.yaml for the app and the web e2e tests.
//
// Prism parses every multipart part as a plain string and keeps only the last
// part per name, so no real FramesRequest (a JSON `meta` part plus repeated
// `frames` parts) can pass its validation. This script mocks a copy of the
// contract with ONLY that one request schema loosened to `type: object`; every
// other request and all responses are still validated. The exact multipart
// shape is covered by Jest (src/api/__tests__) and the backend contract test.
//
//   node scripts/mock-api.mjs [port]
import { spawn } from 'node:child_process';
import { mkdirSync, readFileSync, writeFileSync } from 'node:fs';
import { dirname, join } from 'node:path';
import { fileURLToPath } from 'node:url';

import { load } from 'js-yaml';

const root = join(dirname(fileURLToPath(import.meta.url)), '..');
const port = process.argv[2] ?? '4010';

const spec = load(readFileSync(join(root, '..', 'contracts', 'openapi.yaml'), 'utf8'));
spec.paths['/v1/recognize/frames'].post.requestBody.content['multipart/form-data'].schema = { type: 'object' };

const outDir = join(root, '.mock');
mkdirSync(outDir, { recursive: true });
const outFile = join(outDir, 'openapi.mock.json');
writeFileSync(outFile, JSON.stringify(spec, null, 2));

const prism = join(root, 'node_modules', '@stoplight', 'prism-cli', 'dist', 'index.js');
const child = spawn(process.execPath, [prism, 'mock', outFile, '-p', port], { stdio: 'inherit' });
for (const signal of ['SIGINT', 'SIGTERM']) process.on(signal, () => child.kill(signal));
child.on('exit', (code) => process.exit(code ?? 0));
