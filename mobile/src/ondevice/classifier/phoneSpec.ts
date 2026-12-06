/** One gloss the model can output, in model output order. */
export type Label = { gloss: string; english: string };

/**
 * What the phone needs to prepare a window and decide on it: phone.json, written by the backend's
 * `asl_ml.onnx_export --bundle-to` from the model artifact.
 */
export type PhoneSpec = {
  modelId: string;
  numFrames: number;
  /** Indices into MediaPipe Holistic's 543-point layout (face, left hand, pose, right hand). */
  keypointIndices: number[];
  /** Frame width / height the model was trained on (ASL_ASPECT_REF on the server). */
  aspectRef: number;
  confidenceThreshold: number;
  labels: Label[];
};

/** Thrown when the app has the placeholder instead of an exported model. */
export class ClassifierMissingError extends Error {
  constructor() {
    super(
      'This app has no sign classifier for the phone. On the laptop, run asl_ml.onnx_export --bundle-to ' +
        '(docs/results/onnx_export), then reload the app.',
    );
  }
}

const isRecord = (v: unknown): v is Record<string, unknown> => typeof v === 'object' && v !== null;
const isCount = (v: unknown): v is number => typeof v === 'number' && Number.isInteger(v) && v > 0;

/** '4:3' -> 4/3, as asl_ml.preprocess.parse_aspect. */
function parseAspect(spec: unknown): number {
  const m = typeof spec === 'string' ? /^(\d+(?:\.\d+)?)[:x](\d+(?:\.\d+)?)$/.exec(spec) : null;
  if (!m || Number(m[1]) <= 0 || Number(m[2]) <= 0) throw new Error(`phone.json: bad aspect_ref ${String(spec)}`);
  return Number(m[1]) / Number(m[2]);
}

function parseLabel(v: unknown, i: number): Label {
  if (!isRecord(v) || typeof v.gloss !== 'string' || typeof v.english !== 'string') {
    throw new Error(`phone.json: label ${i} needs gloss and english`);
  }
  return { gloss: v.gloss, english: v.english };
}

/**
 * phone.json as a PhoneSpec. Throws ClassifierMissingError for the placeholder, and an Error for
 * a model this port does not prepare the same way as the server (other normalization or fill).
 */
export function parsePhoneSpec(raw: unknown): PhoneSpec {
  if (!isRecord(raw) || raw.missing === true) throw new ClassifierMissingError();
  if (raw.normalization !== 'shoulder' || raw.fill !== 'zero') {
    throw new Error(`phone.json: only shoulder normalization and zero fill are supported`);
  }
  const indices = raw.keypoint_indices;
  if (!Array.isArray(indices) || !indices.every((i) => Number.isInteger(i) && i >= 0 && i < 543)) {
    throw new Error('phone.json: keypoint_indices must be indices into the 543 points');
  }
  const tau = raw.confidence_threshold;
  if (typeof tau !== 'number' || tau < 0 || tau > 1) throw new Error('phone.json: bad confidence_threshold');
  if (typeof raw.model_id !== 'string' || !isCount(raw.num_frames) || !Array.isArray(raw.labels)) {
    throw new Error('phone.json: model_id, num_frames and labels are required');
  }
  return {
    modelId: raw.model_id,
    numFrames: raw.num_frames,
    keypointIndices: indices,
    aspectRef: parseAspect(raw.aspect_ref),
    confidenceThreshold: tau,
    labels: raw.labels.map(parseLabel),
  };
}
