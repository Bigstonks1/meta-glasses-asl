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

/**
 * One window's landmarks as the model input (num_frames, K, 2), flattened: the same steps as the
 * server (asl_ml.preprocess with config.json's shoulder normalization and zero fill). `size` is
 * the source image's [width, height]: y is scaled to the model's frame shape first (correct_aspect).
 * Frames resample to num_frames by nearest index; points not detected are 0.
 */
export function modelInput(frames: LandmarkFrame[], size: readonly [number, number] | undefined, spec: PhoneSpec): Float32Array {
  const scale = aspectScale(size, spec.aspectRef);
  const at = (f: LandmarkFrame, i: number): XY | null => {
    const p = point(f, i);
    return p ? [p[0], p[1] * scale] : null;
  };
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
