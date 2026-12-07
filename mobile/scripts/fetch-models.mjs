// Downloads the on-device landmark model (FR13) into assets/models/ if it is missing or wrong.
// Google MediaPipe Holistic Landmarker, float16, Apache-2.0. Not committed (13.7 MB).
import { Buffer } from 'node:buffer';
import { createHash } from 'node:crypto';
import { execFileSync } from 'node:child_process';
import { existsSync, mkdirSync, mkdtempSync, readFileSync, rmSync, writeFileSync } from 'node:fs';
import { tmpdir } from 'node:os';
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
for (const variant of ['fp32', 'int8', 'webcam', 'kaggle']) {
  const dir = join(dirname(MODEL.path), 'classifier', variant);
  if (existsSync(join(dir, 'phone.json'))) continue;
  mkdirSync(dir, { recursive: true });
  writeFileSync(join(dir, 'phone.json'), '{"missing": true}\n');
  writeFileSync(join(dir, 'model.onnx'), '');
  console.log(`No ${variant} sign classifier: wrote placeholders in ${dir}.`);
}

// ONNX Runtime for iOS (the phone classifier's native module): a static xcframework from Microsoft's
// signed NuGet package. The onnxruntime-c pod downloads from download.onnxruntime.ai, which no longer
// serves files. Only macOS builds the iOS app, so other machines skip the 157 MB download.
const ORT = {
  url: 'https://api.nuget.org/v3-flatcontainer/microsoft.ml.onnxruntime/1.30.0/microsoft.ml.onnxruntime.1.30.0.nupkg',
  entry: 'runtimes/ios/native/onnxruntime.xcframework.zip',
  sha256: 'eb5939cdf6f3d406e694b35accd1e0298b452966c15d6ab5f0e671b9b29398a9',
  dir: join(dirname(fileURLToPath(import.meta.url)), '..', 'modules', 'phone-classifier', 'ios'),
};
if (process.platform === 'darwin' || process.env.FETCH_ORT_IOS === '1') {
  const target = join(ORT.dir, 'onnxruntime.xcframework');
  if (existsSync(join(target, 'Info.plist'))) {
    console.log('ONNX Runtime for iOS already present.');
  } else {
    console.log(`Downloading ONNX Runtime for iOS from ${ORT.url}`);
    const res = await fetch(ORT.url);
    if (!res.ok) throw new Error(`Download failed: HTTP ${res.status}`);
    const tmp = mkdtempSync(join(tmpdir(), 'ort-'));
    const nupkg = join(tmp, 'ort.nupkg');
    writeFileSync(nupkg, Buffer.from(await res.arrayBuffer()));
    const zip = execFileSync('unzip', ['-p', nupkg, ORT.entry], { maxBuffer: 256 * 1024 * 1024 });
    if (sha256(zip) !== ORT.sha256) throw new Error('The ONNX Runtime xcframework has the wrong checksum. Not used.');
    writeFileSync(join(tmp, 'xcf.zip'), zip);
    execFileSync('unzip', ['-q', '-o', join(tmp, 'xcf.zip'), '-d', ORT.dir]);
    rmSync(tmp, { recursive: true, force: true });
    console.log(`Saved ${target}.`);
  }
}
