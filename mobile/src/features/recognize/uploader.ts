import {
  type ApiClient,
  type FramesMeta,
  type LandmarkFrame,
  type RecognitionResult,
  type StreamChunkMeta,
  type StreamChunkResult,
  type WindowFinishMeta,
  recognizeFrames,
  recognizeLandmarks,
} from '../../api/client';
import type { SessionChannel } from '../../api/sessionChannel';
import type { LandmarkedFrame } from '../../ondevice/landmarkingSource';
import type { Frame } from '../../sources/types';

type Sent<R> = { result: R; payloadBytes?: number };

/**
 * How a window or stream reaches the server: JPEG frames (server landmarks) or
 * landmarks computed on the phone (FR13). The flows are the same for both, and
 * a session's chunks go through its channel (HTTP or WebSocket).
 * `chunk` resolves with a null result when there was nothing to send.
 */
export type Uploader<F extends Frame> = {
  chunk(channel: SessionChannel, meta: StreamChunkMeta, frames: F[]): Promise<Sent<StreamChunkResult | null>>;
  finish(channel: SessionChannel, meta: WindowFinishMeta, frames: F[]): Promise<Sent<RecognitionResult>>;
  whole(client: ApiClient, meta: FramesMeta, frames: F[], timeoutMs?: number): Promise<Sent<RecognitionResult>>;
};

export const jpegUploader: Uploader<Frame> = {
  chunk: (channel, meta, frames) => channel.chunk(meta, frames),
  finish: (channel, meta, frames) => channel.finishWindow(meta, frames),
  whole: recognizeFrames,
};

/** The frames MediaPipe found a body in, and the size of the images they come from. */
function bodies(frames: LandmarkedFrame[]): { frames: LandmarkFrame[]; size?: [number, number] } {
  const found = frames.flatMap((f) => (f.landmarks ? [f.landmarks] : []));
  return { frames: found, size: frames[0]?.size };
}

export const landmarkUploader: Uploader<LandmarkedFrame> = {
  async chunk(channel, meta, frames) {
    const b = bodies(frames);
    if (b.frames.length === 0) return { result: null, payloadBytes: 0 };
    return channel.landmarks({
      seq: meta.seq,
      fps: meta.fps,
      frames: b.frames,
      ...(meta.client_request_id ? { client_request_id: meta.client_request_id } : {}),
      ...(b.size ? { source_resolution: b.size } : {}),
    });
  },
  async finish(channel, meta, frames) {
    const last = await landmarkUploader.chunk(
      channel,
      { seq: meta.seq, fps: meta.fps, frame_timestamps_ms: frames.map((f) => f.t_ms) },
      frames,
    );
    const seq = last.result ? meta.seq + 1 : meta.seq;
    const done = await channel.finishWindow({ ...meta, seq, frame_timestamps_ms: [] }, []);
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
