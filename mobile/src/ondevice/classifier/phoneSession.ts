import type { LandmarkFrame, RecognitionResult, StreamSession } from '../../api/client';
import type { OpenChannel, SessionChannel } from '../../api/sessionChannel';
import type { Sessions, UploadDeps } from '../../features/recognize/runRecognition';
import { type LatencyLog, saveOnPhone } from '../../features/telemetry/latencyLog';
import { landmarkUploader, type Uploader } from '../../features/recognize/uploader';
import type { LandmarkedFrame } from '../landmarkingSource';
import { decide, handsRatio, MIN_HANDS_RATIO, NO_HANDS } from './decide';
import type { PhoneClassifier } from './phoneClassifier';
import { modelInput } from './preprocess';

/** As the server (asl_server.stream.MIN_WINDOW_FRAMES): fewer frames with a body is an error, not a guess. */
export const MIN_WINDOW_FRAMES = 8;

/** The local stand-in for a window session: nothing times out, and a window is at most a few seconds. */
export function phoneWindowSession(id: string, classifier: PhoneClassifier): StreamSession {
  return {
    session_id: id,
    mode: 'window',
    model_id: classifier.spec.modelId,
    idle_timeout_s: 600,
    max_session_s: 600,
    max_chunk_frames: 45,
    recommended_chunk_ms: 500,
  };
}

const notOnPhone = (what: string) => Promise.reject(new Error(`A window recognized on the phone takes landmarks only, not ${what}`));

/**
 * A window session on the phone (stage 2): landmark chunks are kept in memory, and finishWindow
 * classifies them as the server would, so the recognize flow is the same with no laptop.
 */
export function phoneChannel(classifier: PhoneClassifier, topK: number, now: () => number = Date.now): OpenChannel {
  return async ({ session_id }): Promise<SessionChannel> => {
    let frames: LandmarkFrame[] = [];
    let size: [number, number] | undefined;
    return {
      chunk: () => notOnPhone('frames'),
      end: () => notOnPhone('a stream end'),
      async landmarks(chunk) {
        const last = frames.at(-1)?.t_ms ?? -Infinity;
        frames.push(...chunk.frames.filter((f) => f.t_ms > last));
        const [w, h] = chunk.source_resolution ?? [];
        size ??= w !== undefined && h !== undefined ? [w, h] : undefined;
        return {
          result: {
            session_id,
            request_id: `${session_id}-${chunk.seq}`,
            seq: chunk.seq,
            segments: [],
            signing: false,
            model_id: classifier.spec.modelId,
            timings: { total_server_ms: 0 },
          },
          payloadBytes: 0,
        };
      },
      async finishWindow(meta) {
        const t0 = now();
        if (frames.length < MIN_WINDOW_FRAMES) throw new Error(`Need at least ${MIN_WINDOW_FRAMES} frames, got ${frames.length}`);
        const ratio = handsRatio(frames);
        let decision = NO_HANDS;
        let inference_ms: number | undefined;
        if (ratio >= MIN_HANDS_RATIO) {
          const t1 = now();
          decision = decide(await classifier.logits(modelInput(frames, size, classifier.spec)), classifier.spec, topK);
          inference_ms = now() - t1;
        }
        const result: RecognitionResult = {
          request_id: session_id,
          ...(meta.client_request_id ? { client_request_id: meta.client_request_id } : {}),
          ...decision,
          hands_detected_ratio: ratio,
          model_id: classifier.spec.modelId,
          timings: { ...(inference_ms !== undefined ? { inference_ms } : {}), total_server_ms: now() - t0 },
        };
        frames = [];
        return { result, payloadBytes: 0 };
      },
      cancel() {
        frames = [];
      },
    };
  };
}

/** Window sessions that live on the phone: created at once, nothing to drop on the server. */
export function phoneSessions(classifier: PhoneClassifier, newId: () => string = () => Math.random().toString(36).slice(2)): Sessions {
  return {
    create: async () => phoneWindowSession(`phone-${newId()}`, classifier),
    drop: () => {},
  };
}

/**
 * The landmark uploader with the phone as the recognizer: chunks and the window's end go to the
 * phone channel, and a window sent whole (a source that cannot stream) is classified the same way.
 */
export function phoneUploader(classifier: PhoneClassifier, topK: number): Uploader<LandmarkedFrame> {
  const open = phoneChannel(classifier, topK);
  return {
    ...landmarkUploader,
    async whole(_client, meta, frames) {
      const id = meta.client_request_id ?? 'phone';
      const channel = await open(phoneWindowSession(id, classifier));
      const { client_request_id, fps } = meta;
      return landmarkUploader.finish(channel, { seq: 0, fps, frame_timestamps_ms: frames.map((f) => f.t_ms), ...(client_request_id ? { client_request_id } : {}) }, frames);
    },
  };
}

/** A push window recognized on the phone: its session, chunks and answer stay there, and its telemetry is saved in `log`. */
export function onPhone(
  classifier: PhoneClassifier,
  topK: number,
  log: LatencyLog,
): Pick<UploadDeps<LandmarkedFrame>, 'uploader' | 'channel' | 'sessions' | 'reportLatency'> {
  return {
    uploader: phoneUploader(classifier, topK),
    channel: phoneChannel(classifier, topK),
    sessions: phoneSessions(classifier),
    reportLatency: saveOnPhone(log, classifier.spec.modelId),
  };
}
