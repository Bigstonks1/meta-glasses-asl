/** One gloss the model can output, in model output order. */
export type Label = { gloss: string; english: string };

/** What every model's phone.json gives: the labels, the frame shape and the decision threshold. */
type CommonSpec = {
  modelId: string;
  /** Indices into MediaPipe Holistic's 543-point layout (face, left hand, pose, right hand). */
  keypointIndices: number[];
  /** Frame width / height the model was trained on (ASL_ASPECT_REF on the server). */
  aspectRef: number;
  confidenceThreshold: number;
  labels: Label[];
};

/**
 * What the phone needs to prepare a window and decide on it: phone.json, written by the backend's
 * `asl_ml.onnx_export --bundle-to` from the model artifact. `pose`: the served models' input,
 * num_frames frames of shoulder-normalized keypoints. `kaggle_islr`: the Kaggle ISLR 1st model's
 * own input (asl_ml.kaggle_islr.kaggle_input), any number of frames up to maxFrames.
 */
export type PhoneSpec =
  | (CommonSpec & { input: 'pose'; numFrames: number })
  | (CommonSpec & { input: 'kaggle_islr'; centerIndex: number; maxFrames: number });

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

const isPointIndex = (i: unknown): i is number => typeof i === 'number' && Number.isInteger(i) && i >= 0 && i < 543;

/**
 * phone.json as a PhoneSpec. Throws ClassifierMissingError for the placeholder, and an Error for
 * a model this port does not prepare the same way as the server (other normalization or fill).
 */
export function parsePhoneSpec(raw: unknown): PhoneSpec {
  if (!isRecord(raw) || raw.missing === true) throw new ClassifierMissingError();
  const indices = raw.keypoint_indices;
  if (!Array.isArray(indices) || !indices.every(isPointIndex)) {
    throw new Error('phone.json: keypoint_indices must be indices into the 543 points');
  }
  const tau = raw.confidence_threshold;
  if (typeof tau !== 'number' || tau < 0 || tau > 1) throw new Error('phone.json: bad confidence_threshold');
  if (typeof raw.model_id !== 'string' || !Array.isArray(raw.labels)) {
    throw new Error('phone.json: model_id and labels are required');
  }
  const common: CommonSpec = {
    modelId: raw.model_id,
    keypointIndices: indices,
    aspectRef: parseAspect(raw.aspect_ref),
    confidenceThreshold: tau,
    labels: raw.labels.map(parseLabel),
  };
  if (raw.input === 'kaggle_islr') {
    if (!isPointIndex(raw.center_index) || !isCount(raw.max_frames)) {
      throw new Error('phone.json: the Kaggle input needs center_index and max_frames');
    }
    return { ...common, input: 'kaggle_islr', centerIndex: raw.center_index, maxFrames: raw.max_frames };
  }
  if (raw.input !== undefined) throw new Error(`phone.json: unknown input ${String(raw.input)}`);
  if (raw.normalization !== 'shoulder' || raw.fill !== 'zero') {
    throw new Error(`phone.json: only shoulder normalization and zero fill are supported`);
  }
  if (!isCount(raw.num_frames)) throw new Error('phone.json: num_frames is required');
  return { ...common, input: 'pose', numFrames: raw.num_frames };
}
