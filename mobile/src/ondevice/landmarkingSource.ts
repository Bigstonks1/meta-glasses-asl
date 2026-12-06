import type { LandmarkFrame } from '../api/client';
import type { Capture, Frame, FrameSource, StreamInfo } from '../sources/types';
import type { Detection, Landmarker } from './landmarker';

/** A frame with its device landmarks (`landmarks` is null when no body was found). */
export type LandmarkedFrame = Frame & { landmarks: LandmarkFrame | null; size: [number, number] };

/** Frames that may wait behind the one being detected; later ones are dropped until the detector catches up. */
const MAX_WAITING = 2;

/** Called for every detection, in frame order (the on-phone overlay). */
export type OnDetected = (frame: LandmarkedFrame, detection: Detection) => void;

/**
 * Wraps a source so each frame gets device landmarks (FR13) before the caller
 * sees it. Frames are detected one at a time in capture order, as they arrive,
 * so the landmarks are nearly ready when the window closes. A streamed frame
 * that arrives while MAX_WAITING frames already wait is released unseen, so a
 * slow detector lowers the frame rate instead of building a backlog.
 * stopStream() and stop() resolve only after every frame kept so far has been
 * detected and handed on. A detection error stops the stream through `onError`.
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
      let pending = 0; // the frame being detected plus those waiting
      return source.startStream(
        (frame) => {
          if (pending > MAX_WAITING) return source.releaseFrames([frame]);
          pending++;
          queue = queue.then(async () => {
            try {
              if (failed) return source.releaseFrames([frame]);
              onFrame(await detect(frame));
            } catch (e) {
              failed = true;
              source.releaseFrames([frame]);
              onError(e instanceof Error ? e : new Error(String(e)));
            } finally {
              pending--;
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
