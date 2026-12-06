import {
  type ApiClient,
  type FramesMeta,
  type LandmarkFrame,
  type RecognitionResult,
  type StreamChunkMeta,
  type StreamChunkResult,
  type WindowFinishMeta,
  finishWindowSession,
  postStreamChunk,
  postStreamLandmarks,
  recognizeFrames,
  recognizeLandmarks,
} from '../../api/client';
import type { LandmarkedFrame } from '../../ondevice/landmarkingSource';
import type { Frame } from '../../sources/types';

type Sent<R> = { result: R; payloadBytes?: number };

/**
 * How a window or stream reaches the server: JPEG frames (server landmarks) or
 * landmarks computed on the phone (FR13). The flows are the same for both.
 * `chunk` resolves with a null result when there was nothing to send.
 */
export type Uploader<F extends Frame> = {
  chunk(client: ApiClient, sessionId: string, meta: StreamChunkMeta, frames: F[], timeoutMs?: number): Promise<Sent<StreamChunkResult | null>>;
  finish(client: ApiClient, sessionId: string, meta: WindowFinishMeta, frames: F[], timeoutMs?: number): Promise<Sent<RecognitionResult>>;
  whole(client: ApiClient, meta: FramesMeta, frames: F[], timeoutMs?: number): Promise<Sent<RecognitionResult>>;
};

export const jpegUploader: Uploader<Frame> = {
  chunk: postStreamChunk,
  finish: finishWindowSession,
  whole: recognizeFrames,
};

/** The frames MediaPipe found a body in, and the size of the images they come from. */
function bodies(frames: LandmarkedFrame[]): { frames: LandmarkFrame[]; size?: [number, number] } {
  const found = frames.flatMap((f) => (f.landmarks ? [f.landmarks] : []));
  return { frames: found, size: frames[0]?.size };
}

export const landmarkUploader: Uploader<LandmarkedFrame> = {
  async chunk(client, sessionId, meta, frames, timeoutMs) {
    const b = bodies(frames);
    if (b.frames.length === 0) return { result: null, payloadBytes: 0 };
    return postStreamLandmarks(
      client,
      sessionId,
      {
        seq: meta.seq,
        fps: meta.fps,
        frames: b.frames,
        ...(meta.client_request_id ? { client_request_id: meta.client_request_id } : {}),
        ...(b.size ? { source_resolution: b.size } : {}),
      },
      timeoutMs,
    );
  },
  async finish(client, sessionId, meta, frames, timeoutMs) {
    const last = await landmarkUploader.chunk(
      client,
      sessionId,
      { seq: meta.seq, fps: meta.fps, frame_timestamps_ms: frames.map((f) => f.t_ms) },
      frames,
      timeoutMs,
    );
    const seq = last.result ? meta.seq + 1 : meta.seq;
    const done = await finishWindowSession(client, sessionId, { ...meta, seq, frame_timestamps_ms: [] }, [], timeoutMs);
    return { result: done.result, payloadBytes: (last.payloadBytes ?? 0) + (done.payloadBytes ?? 0) };
  },
  async whole(client, meta, frames, timeoutMs) {
    const b = bodies(frames);
    return recognizeLandmarks(
      client,
      {
        source: meta.source,
        fps: meta.fps,
        frames: b.frames,
        top_k: meta.top_k ?? 3,
        ...(meta.session_id ? { session_id: meta.session_id } : {}),
        ...(meta.client_request_id ? { client_request_id: meta.client_request_id } : {}),
        ...(b.size ? { source_resolution: b.size } : {}),
      },
      timeoutMs,
    );
  },
};
