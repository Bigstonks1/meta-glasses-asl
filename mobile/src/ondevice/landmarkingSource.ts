import type { LandmarkFrame } from '../api/client';
import type { Capture, Frame, FrameSource, StreamInfo } from '../sources/types';
import type { Detection, Landmarker } from './landmarker';

/** A frame with its device landmarks (`landmarks` is null when no body was found). */
export type LandmarkedFrame = Frame & { landmarks: LandmarkFrame | null; size: [number, number] };

/** Called for every detection, in frame order (the on-phone overlay). */
export type OnDetected = (frame: LandmarkedFrame, detection: Detection) => void;

/**
 * Wraps a source so each frame gets device landmarks (FR13) before the caller
 * sees it. Frames are detected one at a time in capture order, as they arrive,
 * so the landmarks are nearly ready when the window closes. stopStream() and
 * stop() resolve only after every frame captured so far has been detected and
 * handed on. A detection error stops the stream through `onError`.
 */
export function withLandmarks(
  source: FrameSource,
  landmarker: Landmarker,
  onDetected: OnDetected = () => {},
): FrameSource<LandmarkedFrame> {
  let queue: Promise<void> = Promise.resolve();

  const detect = async (frame: Frame): Promise<LandmarkedFrame> => {
    const d = await landmarker.detect(frame.uri, frame.t_ms);
    const out = { ...frame, landmarks: d.frame, size: d.size };
    onDetected(out, d);
    return out;
  };

  return {
    kind: source.kind,
    async start() {
      await landmarker.reset();
      await source.start();
    },
    async stop(): Promise<Capture<LandmarkedFrame>> {
      const capture = await source.stop();
      const frames: LandmarkedFrame[] = [];
      for (const f of capture.frames) frames.push(await detect(f));
      return { ...capture, frames };
    },
    async startStream(onFrame, onError): Promise<StreamInfo> {
      await landmarker.reset();
      let failed = false;
      return source.startStream(
        (frame) => {
          queue = queue.then(async () => {
            if (failed) return source.releaseFrames([frame]);
            try {
              onFrame(await detect(frame));
            } catch (e) {
              failed = true;
              source.releaseFrames([frame]);
              onError(e instanceof Error ? e : new Error(String(e)));
            }
          });
        },
        onError,
      );
    },
    async stopStream() {
      await source.stopStream();
      await queue;
    },
    releaseFrames(frames) {
      source.releaseFrames(frames);
    },
  };
}
