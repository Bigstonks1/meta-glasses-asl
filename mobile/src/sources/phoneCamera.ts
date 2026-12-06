import type { CameraView } from 'expo-camera';
import { File } from 'expo-file-system';
import { SaveFormat, manipulateAsync } from 'expo-image-manipulator';

import { type Capture, type Frame, type FrameSource, JPEG_QUALITY, MAX_LONG_SIDE, type StreamInfo, TARGET_FPS } from './types';

/** One still; `small` is its <= 640 px copy, made while the capture continues. */
type Shot = { uri: string; at: number; width: number; height: number; small: Promise<string> };
type Camera = Pick<CameraView, 'takePictureAsync'>;

export const CAMERA_NOT_READY =
  'The phone camera is not ready. Allow camera access, or switch to Sample frames in Settings.';

/**
 * Phone-camera source without extra native deps: grabs stills from a mounted,
 * ready <CameraView> (expo-camera has no JS frame stream), at most TARGET_FPS
 * (a fast camera would otherwise flood the request: the emulator manages ~35 fps),
 * and downsizes each to <= 640 px in the background so little work is left once
 * the window closes. A slow camera simply yields fewer frames, so the meta
 * reports the measured fps and each frame's real t_ms (when its still came back,
 * relative to the first). Temporary JPEGs are deleted by cleanup() after upload.
 */
export function createPhoneCameraSource(
  getCamera: () => Camera | null,
  now: () => number = Date.now,
  resize: (uri: string, width: number, height: number) => Promise<string> = downsize,
  readyTimeoutMs = 3000,
): FrameSource {
  let running = false;
  let loop: Promise<Shot[]> = Promise.resolve([]);
  let streaming = false;
  let streamDone: Promise<void> = Promise.resolve();

  async function readyCamera(): Promise<Camera> {
    // The preview can take seconds to become ready (first launch, emulator): wait a little.
    let camera = getCamera();
    for (let waited = 0; !camera && waited < readyTimeoutMs; waited += 100) {
      await new Promise((r) => setTimeout(r, 100));
      camera = getCamera();
    }
    if (!camera) throw new Error(CAMERA_NOT_READY);
    return camera;
  }

  async function grab(camera: Camera, shots: Shot[]): Promise<Shot[]> {
    const interval = 1000 / TARGET_FPS;
    while (running) {
      const asked = now();
      const pic = await camera.takePictureAsync({ quality: JPEG_QUALITY, skipProcessing: true, shutterSound: false });
      if (!pic) throw new Error('it returned no picture');
      const small = resize(pic.uri, pic.width, pic.height);
      small.catch(() => {}); // awaited in stop()
      shots.push({ uri: pic.uri, at: now(), width: pic.width, height: pic.height, small });
      const wait = interval - (now() - asked);
      if (wait > 0 && running) await new Promise((r) => setTimeout(r, wait));
    }
    return shots;
  }

  return {
    kind: 'phone_camera',
    async start() {
      const camera = await readyCamera();
      running = true;
      const shots: Shot[] = [];
      loop = grab(camera, shots).catch((e: unknown) => {
        running = false;
        deleteFiles(shots.map((s) => s.uri));
        throw new Error(`The phone camera stopped: ${e instanceof Error ? e.message : String(e)}`);
      });
      loop.catch(() => {}); // surfaced by stop(); avoids an unhandled rejection in between
    },
    async stop(): Promise<Capture> {
      running = false;
      const shots = await loop;
      const t0 = shots[0]?.at ?? 0;
      const smalls = await Promise.all(shots.map((s) => s.small));
      const frames = shots.map((s, i) => ({ uri: smalls[i], t_ms: s.at - t0 }));
      const span = frames.length > 1 ? frames[frames.length - 1].t_ms / 1000 : 0;
      const fps = span > 0 ? (frames.length - 1) / span : 1;
      const first = shots[0];
      return {
        frames,
        fps: Math.round(Math.min(60, Math.max(0.1, fps)) * 10) / 10,
        sourceResolution: first ? [first.width, first.height] : undefined,
        cleanup: async () => deleteFiles([...shots.map((s) => s.uri), ...frames.map((f) => f.uri)]),
      };
    },
    /**
     * The same still loop, without an end: each still is downsized, its original
     * deleted, and the small copy handed to `onFrame` in capture order. Resolves
     * after the first still. The small copies are deleted by releaseFrames().
     */
    async startStream(onFrame: (frame: Frame) => void, onError: (e: Error) => void): Promise<StreamInfo> {
      const camera = await readyCamera();
      streaming = true;
      let t0: number | undefined;
      let delivered: Promise<void> = Promise.resolve();
      let firstShot: (info: StreamInfo) => void = () => {};
      let started = false;
      let resizeError: unknown;
      const info = new Promise<StreamInfo>((resolve) => (firstShot = resolve));
      const interval = 1000 / TARGET_FPS;

      const run = async () => {
        while (streaming) {
          const asked = now();
          const pic = await camera.takePictureAsync({ quality: JPEG_QUALITY, skipProcessing: true, shutterSound: false });
          if (!pic) throw new Error('it returned no picture');
          const at = now();
          t0 ??= at;
          const t_ms = at - t0;
          const small = resize(pic.uri, pic.width, pic.height).finally(() => deleteFiles([pic.uri]));
          small.catch((e: unknown) => {
            streaming = false;
            resizeError ??= e;
          });
          delivered = delivered.then(() => small).then((uri) => onFrame({ uri, t_ms }), () => {});
          if (!started) {
            started = true;
            firstShot({ fps: TARGET_FPS, sourceResolution: [pic.width, pic.height] });
          }
          const wait = interval - (now() - asked);
          if (wait > 0 && streaming) await new Promise((r) => setTimeout(r, wait));
        }
        await delivered;
        if (resizeError) throw resizeError instanceof Error ? resizeError : new Error(String(resizeError));
      };
      const failure = new Promise<never>((_, reject) => {
        streamDone = run().catch((e: unknown) => {
          streaming = false;
          const error = new Error(`The phone camera stopped: ${e instanceof Error ? e.message : String(e)}`);
          if (started) onError(error);
          reject(error);
        });
      });
      failure.catch(() => {}); // after the first still, failures go to onError
      return Promise.race([info, failure]);
    },
    async stopStream() {
      streaming = false;
      await streamDone;
    },
    releaseFrames(frames: Frame[]) {
      deleteFiles(frames.map((f) => f.uri));
    },
  };
}

export function deleteFiles(uris: string[]) {
  for (const uri of uris) {
    try {
      new File(uri).delete();
    } catch {
      // already gone
    }
  }
}

/** Re-encodes a JPEG at <= 640 px long side, q0.7. Pass 0 x 0 when the size is unknown. */
export async function downsize(uri: string, width: number, height: number): Promise<string> {
  if (!width || !height) {
    const probe = await manipulateAsync(uri, []);
    ({ width, height } = probe);
    deleteFiles([probe.uri]);
  }
  const scale = MAX_LONG_SIDE / Math.max(width, height);
  const size = width >= height ? { width: MAX_LONG_SIDE } : { height: MAX_LONG_SIDE };
  const out = await manipulateAsync(uri, scale < 1 ? [{ resize: size }] : [], {
    compress: JPEG_QUALITY,
    format: SaveFormat.JPEG,
  });
  return out.uri;
}
