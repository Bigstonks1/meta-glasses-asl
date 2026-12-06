import { Asset } from 'expo-asset';
import { requireOptionalNativeModule } from 'expo';

import { parsePhoneSpec, type PhoneSpec } from './phoneSpec';

/** Which exported model runs on the phone (docs/results/onnx_export). */
export type ClassifierVariant = 'fp32' | 'int8';

/** The sign classifier on the phone: the model's logits for one prepared window. */
export type PhoneClassifier = {
  spec: PhoneSpec;
  logits(input: Float32Array): Promise<number[]>;
};

/** Thrown when this build has no ONNX Runtime module (web, Jest, or a build before stage 2). */
export class ClassifierUnavailableError extends Error {
  constructor() {
    super('This build cannot recognize signs on the phone. Install a newer build, or let the laptop recognize them.');
  }
}

type NativeModule = {
  load(modelPath: string): Promise<void>;
  run(input: number[], shape: number[]): Promise<number[]>;
};

// Static requires inside a function: Metro bundles them, and Jest never loads the gitignored model files.
/* eslint-disable @typescript-eslint/no-require-imports -- phone.json must load lazily, like the model */
function bundle(variant: ClassifierVariant): { spec: unknown; model: number } {
  return variant === 'fp32'
    ? { spec: require('../../../assets/models/classifier/fp32/phone.json'), model: require('../../../assets/models/classifier/fp32/model.onnx') }
    : { spec: require('../../../assets/models/classifier/int8/phone.json'), model: require('../../../assets/models/classifier/int8/model.onnx') };
}
/* eslint-enable @typescript-eslint/no-require-imports */

let loaded: { variant: ClassifierVariant; classifier: Promise<PhoneClassifier> } | null = null;

/** The chosen variant, loaded into ONNX Runtime once; picking the other variant replaces it. */
export function loadPhoneClassifier(variant: ClassifierVariant): Promise<PhoneClassifier> {
  if (loaded?.variant === variant) return loaded.classifier;
  const classifier = (async () => {
    const native = requireOptionalNativeModule<NativeModule>('PhoneClassifier');
    if (!native) throw new ClassifierUnavailableError();
    const { spec: raw, model } = bundle(variant);
    const spec = parsePhoneSpec(raw);
    const [asset] = await Asset.loadAsync(model);
    if (!asset.localUri) throw new Error('The sign classifier could not be loaded from the app bundle');
    await native.load(asset.localUri);
    const shape = [1, spec.numFrames, spec.keypointIndices.length, 2];
    return { spec, logits: (input: Float32Array) => native.run(Array.from(input), shape) };
  })();
  const entry = { variant, classifier };
  loaded = entry;
  classifier.catch(() => {
    if (loaded === entry) loaded = null;
  });
  return classifier;
}
