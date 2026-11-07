import type { FrameSource } from './types';

/**
 * Placeholder seam for the Oakley Meta HSTN stream.
 *
 * W1 spike: wire this to `@chrisgocode/expo-meta-wearables-dat` (or our own thin
 * Expo module around Meta's Swift package). The adapter only needs to:
 *   start(): begin buffering frames from the DAT stream,
 *   stop():  return them downsampled to <= 640 px, ~15 fps, JPEG q~70.
 * Until then it fails loudly so the UI tells the wearer to switch sources (US4).
 */
export function createGlassesSource(): FrameSource {
  return {
    kind: 'glasses',
    async start() {
      throw new Error('The glasses camera is not connected in this build. Switch to the phone camera in Settings.');
    },
    async stop() {
      return { frames: [], fps: 15 };
    },
  };
}
