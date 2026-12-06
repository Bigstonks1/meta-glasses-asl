// Starts the Prism mock of contracts/openapi.yaml for the app and the web e2e tests.
//
// Prism parses every multipart part as a plain string and keeps only the last
// part per name, so no real FramesRequest, StreamChunkRequest or WindowFinishRequest (a JSON
// `meta` part plus repeated `frames` parts) can pass its validation. This script mocks a
// copy of the contract with ONLY those multipart request schemas loosened to
// `type: object`; every other request and all responses are still validated. The exact multipart
// shape is covered by Jest (src/api/__tests__) and the backend contract test.
//
// An optional example name (recognized | low_confidence | no_hands) makes that
// contract example the one Prism answers /v1/recognize/frames and
// /v1/sessions/{id}/recognize with (it serves the first one), so the unsure-result UI can be
// tested without a real server.
//
//   node scripts/mock-api.mjs [port] [example]
import { spawn } from 'node:child_process';
import { mkdirSync, readFileSync, writeFileSync } from 'node:fs';
import { dirname, join } from 'node:path';
import { fileURLToPath } from 'node:url';

import { load } from 'js-yaml';

const root = join(dirname(fileURLToPath(import.meta.url)), '..');
const port = process.argv[2] ?? '4010';
const example = process.argv[3];

const spec = load(readFileSync(join(root, '..', 'contracts', 'openapi.yaml'), 'utf8'));
const frames = spec.paths['/v1/recognize/frames'].post;
frames.requestBody.content['multipart/form-data'].schema = { type: 'object' };
spec.paths['/v1/sessions/{session_id}/frames'].post.requestBody.content['multipart/form-data'].schema = { type: 'object' };
const finish = spec.paths['/v1/sessions/{session_id}/recognize'].post;
finish.requestBody.content['multipart/form-data'].schema = { type: 'object' };
if (example) {
  const content = frames.responses['200'].content['application/json'];
  if (!content.examples[example]) throw new Error(`No example "${example}" in the contract`);
  content.examples = { [example]: content.examples[example] };
}
finish.responses['200'].content['application/json'] = frames.responses['200'].content['application/json'];

const outDir = join(root, '.mock');
mkdirSync(outDir, { recursive: true });
const outFile = join(outDir, `openapi.mock${example ? `.${example}` : ''}.json`);
writeFileSync(outFile, JSON.stringify(spec, null, 2));

const prism = join(root, 'node_modules', '@stoplight', 'prism-cli', 'dist', 'index.js');
const child = spawn(process.execPath, [prism, 'mock', outFile, '-p', port], { stdio: 'inherit' });
for (const signal of ['SIGINT', 'SIGTERM']) process.on(signal, () => child.kill(signal));
child.on('exit', (code) => process.exit(code ?? 0));
