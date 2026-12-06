// Downloads the on-device landmark model (FR13) into assets/models/ if it is missing or wrong.
// Google MediaPipe Holistic Landmarker, float16, Apache-2.0. Not committed (13.7 MB).
import { Buffer } from 'node:buffer';
import { createHash } from 'node:crypto';
import { existsSync, mkdirSync, readFileSync, writeFileSync } from 'node:fs';
import { dirname, join } from 'node:path';
import { fileURLToPath } from 'node:url';

const MODEL = {
  url: 'https://storage.googleapis.com/mediapipe-models/holistic_landmarker/holistic_landmarker/float16/latest/holistic_landmarker.task',
  sha256: 'e2dab61191e2dcd0a15f943d8e3ed1dce13c82dfa597b9dd39f562975a50c3f8',
  path: join(dirname(fileURLToPath(import.meta.url)), '..', 'assets', 'models', 'holistic_landmarker.task'),
};

const sha256 = (buf) => createHash('sha256').update(buf).digest('hex');

if (existsSync(MODEL.path) && sha256(readFileSync(MODEL.path)) === MODEL.sha256) {
  console.log('Landmark model already present.');
} else {
  console.log(`Downloading the landmark model from ${MODEL.url}`);
  const res = await fetch(MODEL.url);
  if (!res.ok) throw new Error(`Download failed: HTTP ${res.status}`);
  const buf = Buffer.from(await res.arrayBuffer());
  if (sha256(buf) !== MODEL.sha256) throw new Error('The downloaded model has the wrong checksum. Not saved.');
  mkdirSync(dirname(MODEL.path), { recursive: true });
  writeFileSync(MODEL.path, buf);
  console.log(`Saved ${MODEL.path} (${buf.length} bytes).`);
}

// The sign classifier (stage 2) is trained on ASL Citizen, whose license forbids redistributing it,
// so it is never downloaded or committed: `asl_ml.onnx_export --bundle-to` copies it here from the
// artifacts folder. Until then, placeholders keep the app bundling; the app says the model is missing.
for (const variant of ['fp32', 'int8']) {
  const dir = join(dirname(MODEL.path), 'classifier', variant);
  if (existsSync(join(dir, 'phone.json'))) continue;
  mkdirSync(dir, { recursive: true });
  writeFileSync(join(dir, 'phone.json'), '{"missing": true}\n');
  writeFileSync(join(dir, 'model.onnx'), '');
  console.log(`No ${variant} sign classifier: wrote placeholders in ${dir}.`);
}
