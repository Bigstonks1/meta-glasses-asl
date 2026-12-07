import type { LandmarkFrame } from '../../api/client';
import type { PhoneSpec } from './phoneSpec';

// MediaPipe Holistic's 543-point layout, as asl_ml.landmarks.PARTS.
const LEFT_HAND = 468;
const POSE = 489;
const RIGHT_HAND = 522;
const LEFT_SHOULDER = POSE + 11;
const RIGHT_SHOULDER = POSE + 12;

type XY = readonly [number, number];

/** Point `i` of the 543-point layout, or null when its part was not detected. */
function point(f: LandmarkFrame, i: number): XY | null {
  const [part, at] =
    i < LEFT_HAND ? [f.face, i] : i < POSE ? [f.left_hand, i - LEFT_HAND] : i < RIGHT_HAND ? [f.pose, i - POSE] : [f.right_hand, i - RIGHT_HAND];
  const p = part?.[at];
  return p ? [p[0], p[1]] : null;
}

/** The factor y is scaled by to give a [width, height] frame the model's frame shape (asl_ml.preprocess.correct_aspect). */
export function aspectScale(size: readonly [number, number] | undefined, aspectRef: number): number {
  const k = size ? (aspectRef * size[1]) / size[0] : 1;
  return Math.abs(k - 1) < 1e-9 ? 1 : k;
}

/** NumPy's rounding: halves go to the even neighbour. */
function roundHalfEven(v: number): number {
  const r = Math.round(v);
  return r - v === 0.5 && r % 2 !== 0 ? r - 1 : r;
}

/** Clip-mean shoulder midpoint and width, as asl_ml.preprocess.shoulder_frame; (0.5, 0.5) and 1 without a usable pose. */
function shoulderFrame(frames: XY[][]): { cx: number; cy: number; width: number } {
  let cx = 0;
  let cy = 0;
  let width = 0;
  let n = 0;
  for (const [l, r] of frames) {
    cx += (l[0] + r[0]) / 2;
    cy += (l[1] + r[1]) / 2;
    width += Math.hypot(l[0] - r[0], l[1] - r[1]);
    n++;
  }
  if (n === 0 || !(width / n >= 1e-6)) return { cx: 0.5, cy: 0.5, width: 1 };
  return { cx: cx / n, cy: cy / n, width: width / n };
}

/** Point `i` with y scaled to the model's frame shape, or null when its part was not detected. */
function scaledPoint(size: readonly [number, number] | undefined, aspectRef: number) {
  const scale = aspectScale(size, aspectRef);
  return (f: LandmarkFrame, i: number): XY | null => {
    const p = point(f, i);
    return p ? [p[0], p[1] * scale] : null;
  };
}

/**
 * One window's landmarks as the model input, flattened. `size` is the source image's
 * [width, height]: y is scaled to the model's frame shape first (correct_aspect).
 */
export function modelInput(frames: LandmarkFrame[], size: readonly [number, number] | undefined, spec: PhoneSpec): Float32Array {
  return spec.input === 'kaggle_islr' ? kaggleInput(frames, size, spec) : poseInput(frames, size, spec);
}

/** The ONNX input shape of a modelInput result. */
export function inputShape(spec: PhoneSpec, length: number): number[] {
  if (spec.input === 'kaggle_islr') {
    const width = spec.keypointIndices.length * 2 * 3;
    return [1, length / width, width];
  }
  return [1, spec.numFrames, spec.keypointIndices.length, 2];
}

/**
 * The Kaggle ISLR 1st model's input (T, K * 2 * 3), as asl_ml.kaggle_islr.kaggle_input: x and y
 * centered on the clip-mean of the center point (0.5 if never seen) and divided by their own
 * spread over all frames and keypoints, then each frame's points, their change to the next frame
 * and to the frame after. At most maxFrames frames; points not detected, and changes from or to
 * them, are 0.
 */
function kaggleInput(
  frames: LandmarkFrame[],
  size: readonly [number, number] | undefined,
  spec: Extract<PhoneSpec, { input: 'kaggle_islr' }>,
): Float32Array {
  const at = scaledPoint(size, spec.aspectRef);
  const kps = spec.keypointIndices;
  const centers = frames.flatMap((f) => {
    const p = at(f, spec.centerIndex);
    return p ? [p] : [];
  });
  const mean = [0, 1].map((c) => (centers.length ? centers.reduce((a, p) => a + p[c], 0) / centers.length : 0.5));
  const std = [0, 1].map((c) => {
    let sum = 0;
    let n = 0;
    for (const f of frames) {
      for (const i of kps) {
        const p = at(f, i);
        if (p) {
          sum += (p[c] - mean[c]) ** 2;
          n++;
        }
      }
    }
    return n ? Math.sqrt(sum / n) : NaN;
  });

  const t = Math.min(frames.length, spec.maxFrames);
  const x: number[][] = frames.slice(0, t).map((f) =>
    kps.flatMap((i) => {
      const p = at(f, i);
      return p ? [(p[0] - mean[0]) / std[0], (p[1] - mean[1]) / std[1]] : [NaN, NaN];
    }),
  );
  const width = kps.length * 2;
  const out = new Float32Array(t * width * 3);
  const put = (o: number, v: number) => {
    out[o] = Number.isFinite(v) ? v : 0;
  };
  for (let r = 0; r < t; r++) {
    for (let j = 0; j < width; j++) {
      const o = r * width * 3 + j;
      put(o, x[r][j]);
      if (r + 1 < t) put(o + width, x[r + 1][j] - x[r][j]);
      if (r + 2 < t) put(o + 2 * width, x[r + 2][j] - x[r][j]);
    }
  }
  return out;
}

/**
 * The served models' input (num_frames, K, 2): the same steps as the server (asl_ml.preprocess
 * with config.json's shoulder normalization and zero fill). Frames resample to num_frames by
 * nearest index; points not detected are 0.
 */
function poseInput(
  frames: LandmarkFrame[],
  size: readonly [number, number] | undefined,
  spec: Extract<PhoneSpec, { input: 'pose' }>,
): Float32Array {
  const at = scaledPoint(size, spec.aspectRef);
  const shoulders = frames.flatMap((f) => {
    const l = at(f, LEFT_SHOULDER);
    const r = at(f, RIGHT_SHOULDER);
    return l && r ? [[l, r]] : [];
  });
  const { cx, cy, width } = shoulderFrame(shoulders);

  const n = spec.numFrames;
  const kps = spec.keypointIndices;
  const out = new Float32Array(n * kps.length * 2);
  if (frames.length === 0) return out;
  const step = n > 1 ? (frames.length - 1) / (n - 1) : 0;
  for (let t = 0; t < n; t++) {
    const f = frames[t === n - 1 ? frames.length - 1 : roundHalfEven(t * step)]; // np.linspace(...).round()
    kps.forEach((idx, j) => {
      const p = at(f, idx);
      if (!p) return;
      const o = (t * kps.length + j) * 2;
      out[o] = (p[0] - cx) / width;
      out[o + 1] = (p[1] - cy) / width;
    });
  }
  return out;
}
