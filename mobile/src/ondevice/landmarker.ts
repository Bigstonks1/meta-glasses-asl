import { Asset } from 'expo-asset';
import { requireOptionalNativeModule } from 'expo';

import type { LandmarkFrame } from '../api/client';

/** One frame's device landmarks. `frame` is null when MediaPipe found no body (no pose). */
export type Detection = { frame: LandmarkFrame | null; size: [number, number]; ms: number };

export interface Landmarker {
  /** Starts a new capture window: video mode needs increasing timestamps. */
  reset(): Promise<void>;
  detect(uri: string, t_ms: number): Promise<Detection>;
}

/** Thrown when this build has no on-device landmarker (web, Jest, or a build before FR13). */
export class OnDeviceUnavailableError extends Error {
  constructor() {
    super('This build cannot compute landmarks on the phone. Install a build with on-device inference, or use server inference.');
  }
}

type NativeModule = {
  load(modelPath: string): Promise<void>;
  reset(): Promise<void>;
  detect(uri: string, timestampMs: number): Promise<unknown>;
};

const POSE = 33;
const HAND = 21;
const FACE = 468;

/** `raw` is flat ([x, y, z, ...]) or one array per point (the iOS module gives the pose that way). */
function points(raw: unknown, n: number, dims: 3 | 4): number[][] | null {
  if (!Array.isArray(raw)) return null;
  const values: unknown[] = raw.every(Array.isArray) ? raw.flat() : raw;
  if (values.length !== n * dims) return null;
  if (!values.every((v): v is number => typeof v === 'number' && Number.isFinite(v))) return null;
  return Array.from({ length: n }, (_, i) => values.slice(i * dims, (i + 1) * dims));
}

/** The native result as a contract LandmarkFrame (iris points dropped, missing parts null). */
export function parseDetection(raw: unknown, t_ms: number): Detection {
  const r: Record<string, unknown> = typeof raw === 'object' && raw !== null ? { ...raw } : {};
  const width = typeof r.width === 'number' ? r.width : 0;
  const height = typeof r.height === 'number' ? r.height : 0;
  if (width <= 0 || height <= 0) throw new Error('The landmarker returned no image size');
  const ms = typeof r.ms === 'number' ? r.ms : 0;
  const pose = points(r.pose, POSE, 4);
  if (!pose) return { frame: null, size: [width, height], ms };
  return {
    frame: {
      t_ms,
      pose,
      left_hand: points(r.leftHand, HAND, 3),
      right_hand: points(r.rightHand, HAND, 3),
      face: points(r.face, FACE, 3),
    },
    size: [width, height],
    ms,
  };
}

let loaded: Promise<Landmarker> | null = null;

/** The device landmarker with the bundled MediaPipe model, loaded once. Rejects with OnDeviceUnavailableError. */
export function loadLandmarker(): Promise<Landmarker> {
  loaded ??= (async () => {
    const native = requireOptionalNativeModule<NativeModule>('HolisticLandmarker');
    if (!native) throw new OnDeviceUnavailableError();
    const [asset] = await Asset.loadAsync(require('../../assets/models/holistic_landmarker.task'));
    if (!asset.localUri) throw new Error('The landmark model could not be loaded from the app bundle');
    await native.load(asset.localUri);
    return {
      reset: () => native.reset(),
      detect: async (uri, t_ms) => parseDetection(await native.detect(uri, t_ms), t_ms),
    };
  })();
  loaded.catch(() => {
    loaded = null;
  });
  return loaded;
}
