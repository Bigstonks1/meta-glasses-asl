import type { LandmarkFrame, Segment, StreamChunkResult, StreamSession } from '../../api/client';
import type { SessionChannel } from '../../api/sessionChannel';
import type { StreamApi } from '../../features/stream/streamController';
import { landmarkUploader } from '../../features/recognize/uploader';
import { type LatencyLog, saveOnPhone } from '../../features/telemetry/latencyLog';
import type { LandmarkedFrame } from '../landmarkingSource';
import { decide, handsRatio, MIN_HANDS_RATIO } from './decide';
import type { PhoneClassifier } from './phoneClassifier';
import { aspectScale, modelInput } from './preprocess';
import { SEGMENTER_CONFIG, Segmenter, type SegmenterConfig, type SegmentSpan } from './segment';

/** Chunk cadence on the phone: no network, so short chunks only cost a little JS time. */
export const PHONE_CHUNK_MS = 500;
const MAX_SESSION_S = 120;

type Options = { config?: SegmenterConfig; now?: () => number; newId?: () => string };

/**
 * A stream session on the phone (FR12 with stage 2): the server's stream session, in memory.
 * Landmark chunks go through the segmenter; each finished sign is classified as the server
 * would (asl_server.stream): crop the buffer, skip segments with too few hands, then decide.
 * Only the landmarks a future segment can still need are kept.
 */
export function phoneStreamChannel(classifier: PhoneClassifier, session: StreamSession, topK: number, opts: Options = {}): SessionChannel {
  const now = opts.now ?? Date.now;
  const newId = opts.newId ?? (() => Math.random().toString(36).slice(2, 14));
  const { spec } = classifier;
  const segmenter = new Segmenter(opts.config ?? SEGMENTER_CONFIG);
  let buffer: LandmarkFrame[] = [];
  let bufferStart = 0; // segmenter frame index of buffer[0]
  let lastT = -Infinity;
  let size: [number, number] | undefined;
  let handsInView: boolean | undefined;
  let ended = false;

  async function emit(spans: SegmentSpan[]): Promise<{ segments: Segment[]; inferenceMs?: number }> {
    if (spans.length === 0) return { segments: [] };
    const t0 = now();
    const segments: Segment[] = [];
    for (const sp of spans) {
      const frames = buffer.slice(sp.start - bufferStart, sp.end - bufferStart + 1);
      const ratio = handsRatio(frames);
      if (ratio < MIN_HANDS_RATIO) continue; // segments without hands are never emitted
      const d = decide(await classifier.logits(modelInput(frames, size, spec)), spec, topK);
      if (d.status === 'no_hands') continue;
      segments.push({
        segment_id: `seg_${newId()}`,
        start_ms: sp.startMs,
        end_ms: sp.endMs,
        status: d.status,
        predictions: d.predictions,
        speak_text: d.speak_text,
        hands_detected_ratio: ratio,
      });
    }
    return { segments, inferenceMs: now() - t0 };
  }

  function result(seq: number | undefined, clientRequestId: string | undefined, out: { segments: Segment[]; inferenceMs?: number }, t0: number): StreamChunkResult {
    return {
      session_id: session.session_id,
      request_id: `${session.session_id}-${seq ?? 'end'}`,
      ...(clientRequestId ? { client_request_id: clientRequestId } : {}),
      ...(seq !== undefined ? { seq } : {}),
      segments: out.segments,
      signing: segmenter.signing,
      ...(handsInView !== undefined ? { hands_in_view: handsInView } : {}),
      model_id: spec.modelId,
      timings: { ...(out.inferenceMs !== undefined ? { inference_ms: out.inferenceMs } : {}), total_server_ms: now() - t0 },
    };
  }

  const notOnPhone = (what: string) => Promise.reject(new Error(`Listening on the phone takes landmarks only, not ${what}`));

  return {
    chunk: () => notOnPhone('frames'),
    finishWindow: () => notOnPhone('a window'),
    async landmarks(chunk) {
      const t0 = now();
      if (ended) throw new Error('The listening session has ended');
      const [w, h] = chunk.source_resolution ?? [];
      size ??= w !== undefined && h !== undefined ? [w, h] : undefined;
      const fresh = chunk.frames.filter((f) => f.t_ms > lastT);
      let out: { segments: Segment[]; inferenceMs?: number } = { segments: [] };
      if (fresh.length > 0) {
        lastT = fresh[fresh.length - 1].t_ms;
        const last = fresh[fresh.length - 1];
        handsInView = last.left_hand !== null || last.right_hand !== null;
        buffer.push(...fresh);
        out = await emit(segmenter.push(fresh, aspectScale(size, spec.aspectRef)));
        const keep = segmenter.trim();
        if (keep > bufferStart) {
          buffer = buffer.slice(keep - bufferStart);
          bufferStart = keep;
        }
      }
      return { result: result(chunk.seq, chunk.client_request_id, out, t0), payloadBytes: 0 };
    },
    async end() {
      const t0 = now();
      if (ended) return result(undefined, undefined, { segments: [] }, t0);
      ended = true;
      const out = await emit(segmenter.flush());
      buffer = [];
      return { ...result(undefined, undefined, out, t0), signing: false };
    },
    cancel() {
      ended = true;
      buffer = [];
    },
  };
}

/**
 * Always listening with the phone as the recognizer: the session, segmentation and
 * classification run on the phone, and latency telemetry is saved in `log`. Nothing reaches the laptop.
 */
export function phoneStreamApi(
  classifier: PhoneClassifier,
  log: LatencyLog,
  opts: Options = {},
): StreamApi<LandmarkedFrame> {
  const newId = opts.newId ?? (() => Math.random().toString(36).slice(2, 14));
  let channel: SessionChannel | undefined;
  return {
    async createSession(body) {
      const session: StreamSession = {
        session_id: `phone-${newId()}`,
        mode: 'stream',
        model_id: classifier.spec.modelId,
        idle_timeout_s: MAX_SESSION_S,
        max_session_s: MAX_SESSION_S,
        max_chunk_frames: 60,
        recommended_chunk_ms: PHONE_CHUNK_MS,
      };
      channel = phoneStreamChannel(classifier, session, body.top_k ?? 3, opts);
      return session;
    },
    postChunk(_id, meta, frames) {
      if (!channel) return Promise.reject(new Error('No session open'));
      return landmarkUploader.chunk(channel, meta, frames);
    },
    endSession: () => (channel ? channel.end() : Promise.reject(new Error('No session open'))),
    reportLatency: saveOnPhone(log, classifier.spec.modelId),
  };
}
