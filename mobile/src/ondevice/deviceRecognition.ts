import { type ApiClient, type DebugCompareResult, debugCompare } from '../api/client';
import { capFrames, MIN_FRAMES } from '../features/recognize/runRecognition';
import { chunkFps } from '../features/stream/streamController';
import type { FrameSource } from '../sources/types';
import { loadLandmarker } from './landmarker';
import { type LandmarkedFrame, withLandmarks } from './landmarkingSource';
import { lastComparison, latestDetection } from './latestDetection';

const LANDMARKER = 'mediapipe-tasks-holistic 1.3';

/** `source` with landmarks computed on the phone, feeding the overlay. Rejects with OnDeviceUnavailableError. */
export async function deviceSource(source: FrameSource): Promise<FrameSource<LandmarkedFrame>> {
  const landmarker = await loadLandmarker();
  return withLandmarks(source, landmarker, (f) => latestDetection.set({ frame: f.landmarks, size: f.size }));
}

/** Sends one window's frames with a body, and their device landmarks, to /v1/debug/compare. */
export async function compareWithServer(client: ApiClient, frames: LandmarkedFrame[], source: FrameSource['kind']): Promise<void> {
  const withBody = capFrames(frames.filter((f) => f.landmarks !== null));
  if (withBody.length < MIN_FRAMES) return;
  const result = await debugCompare(
    client,
    {
      source,
      fps: chunkFps(withBody, 15),
      source_resolution: withBody[0].size,
      client_landmarks: withBody.flatMap((f) => (f.landmarks ? [f.landmarks] : [])),
      client_landmarker: LANDMARKER,
    },
    withBody,
  );
  lastComparison.set(result);
}

const fmt = (d: number | null | undefined) => (d === null || d === undefined ? '-' : d.toFixed(3));

/** One debug line: how far apart the phone's and the laptop's landmarks were, and what each gave. */
export function describeComparison(c: DebugCompareResult): string {
  const { distance: d, hands_detected_ratio: h } = c;
  return [
    `Phone vs laptop (${c.frames} frames): distance pose ${fmt(d.pose)}, left ${fmt(d.left_hand)}, right ${fmt(d.right_hand)}`,
    `hands agree ${Math.round(c.hand_agreement * 100)}% (laptop ${Math.round(h.server * 100)}%, phone ${Math.round(h.client * 100)}%)`,
    `laptop said "${c.server.speak_text}", phone landmarks gave "${c.from_client_landmarks.speak_text}"`,
  ].join('; ');
}
