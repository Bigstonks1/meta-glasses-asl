import type { CameraView } from 'expo-camera';
import { File } from 'expo-file-system';
import { SaveFormat, manipulateAsync } from 'expo-image-manipulator';

import { type Capture, type Frame, type FrameSource, JPEG_QUALITY, MAX_LONG_SIDE } from './types';

type Shot = { uri: string; t_ms: number; width: number; height: number };

/**
 * Minimal phone-camera source: grabs stills from a mounted <CameraView> as fast
 * as the device allows (typically below 15 fps), then downsizes them to <= 640 px.
 * The temporary JPEGs are deleted by cleanup() after upload.
 */
export function createPhoneCameraSource(getCamera: () => CameraView | null, now: () => number = Date.now): FrameSource {
  let running = false;
  let loop: Promise<Shot[]> = Promise.resolve([]);

  async function grab(): Promise<Shot[]> {
    const shots: Shot[] = [];
    const t0 = now();
    while (running) {
      const camera = getCamera();
      if (!camera) throw new Error('The phone camera is not ready yet.');
      const pic = await camera.takePictureAsync({ quality: JPEG_QUALITY, skipProcessing: true, shutterSound: false });
      shots.push({ uri: pic.uri, t_ms: now() - t0, width: pic.width, height: pic.height });
    }
    return shots;
  }

  return {
    kind: 'phone_camera',
    async start() {
      running = true;
      loop = grab();
    },
    async stop(): Promise<Capture> {
      running = false;
      const shots = await loop;
      const frames: Frame[] = [];
      for (const shot of shots) {
        const scale = MAX_LONG_SIDE / Math.max(shot.width, shot.height);
        const resize = shot.width >= shot.height ? { width: MAX_LONG_SIDE } : { height: MAX_LONG_SIDE };
        const out = await manipulateAsync(shot.uri, scale < 1 ? [{ resize }] : [], {
          compress: JPEG_QUALITY,
          format: SaveFormat.JPEG,
        });
        frames.push({ uri: out.uri, t_ms: shot.t_ms });
      }
      const durationS = shots.length > 1 ? shots[shots.length - 1].t_ms / 1000 : 1;
      const fps = Math.min(60, Math.max(1, (shots.length - 1) / durationS));
      const first = shots[0];
      return {
        frames,
        fps: Math.round(fps * 10) / 10,
        sourceResolution: first ? [first.width, first.height] : undefined,
        cleanup: async () => {
          for (const uri of [...shots.map((s) => s.uri), ...frames.map((f) => f.uri)]) {
            try {
              new File(uri).delete();
            } catch {
              // already gone
            }
          }
        },
      };
    },
  };
}
