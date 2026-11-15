import {
  type ApiClient,
  type FramesMeta,
  type LatencyReport,
  type RecognitionResult,
  recognizeFrames,
  reportLatency,
} from '../../api/client';
import type { FrameSource } from '../../sources/types';

export const MAX_WINDOW_MS = 2500; // FR2
export const MIN_FRAMES = 8;
export const MAX_FRAMES = 90;
export const TOP_K = 3;
/**
 * How long to wait for the server before failing with a retry message. Generous: the first request after the
 * server starts includes MediaPipe start-up, which took over 10 s on a busy laptop.
 */
export const REQUEST_TIMEOUT_MS = 20000;

/** How a capture window ends: the wearer finished the sign, or it was abandoned (app left the screen). */
export type StopReason = 'finish' | 'cancel';

/** Thrown when the window was cancelled; nothing was sent. */
export class CancelledError extends Error {
  constructor() {
    super('Listening was cancelled. Nothing was sent.');
  }
}

export type RecognitionDeps = {
  client: ApiClient;
  source: FrameSource;
  sessionId: string;
  speak: (text: string) => Promise<number | undefined>;
  newId?: () => string;
  now?: () => number;
  maxWindowMs?: number;
  /** Ask the server to save this window's landmarks for the glasses test set. */
  storeLandmarks?: boolean;
  requestTimeoutMs?: number;
  /** How the phone reaches the server, for the latency study (LatencyReport.network). */
  network?: LatencyReport['network'];
  /** Called once the source is capturing (after camera start-up), when the window's clock starts. */
  onWindowOpen?: () => void;
  /** Called once the window is closed and frames are being sent. */
  onSending?: () => void;
  /** Called as soon as the server answers, before speech starts. */
  onResult?: (result: RecognitionResult) => void;
};

export type RecognitionOutcome = {
  result: RecognitionResult;
  latency: LatencyReport;
  /** Capture rate sent in the meta (measured for phone_camera). */
  fps: number;
  /** Resolves when telemetry has been posted (or failed; failures are logged, not thrown). */
  telemetry: Promise<void>;
};

/** Resolves with the stop reason, or 'finish' after `ms`, whichever comes first. */
function waitForStop(stop: Promise<StopReason | void>, ms: number): Promise<StopReason | void> {
  let timer: ReturnType<typeof setTimeout> | undefined;
  const timeout = new Promise<StopReason>((resolve) => {
    timer = setTimeout(() => resolve('finish'), ms);
  });
  return Promise.race([stop, timeout]).finally(() => clearTimeout(timer));
}

/** Keeps at most `max` frames, evenly spaced, preserving order. */
export function capFrames<T>(frames: T[], max = MAX_FRAMES): T[] {
  if (frames.length <= max) return frames;
  return Array.from({ length: max }, (_, i) => frames[Math.floor((i * frames.length) / max)]);
}

/**
 * One push-to-recognize cycle: open the window until `stopRequested` resolves
 * or MAX_WINDOW_MS passes, send the frames, speak `speak_text`, report latency.
 * If `stopRequested` resolves with 'cancel', the frames are dropped unsent and
 * this rejects with CancelledError.
 */
export async function runRecognition(
  deps: RecognitionDeps,
  stopRequested: Promise<StopReason | void>,
): Promise<RecognitionOutcome> {
  const now = deps.now ?? Date.now;
  const newId = deps.newId ?? (() => Math.random().toString(36).slice(2));
  const clientRequestId = newId();

  const captureStart = now();
  await deps.source.start();
  deps.onWindowOpen?.();
  const reason = await waitForStop(stopRequested, deps.maxWindowMs ?? MAX_WINDOW_MS);
  const captureEnd = now();
  const capture = await deps.source.stop();

  try {
    if (reason === 'cancel') throw new CancelledError();
    deps.onSending?.();
    const frames = capFrames(capture.frames);
    if (frames.length < MIN_FRAMES) {
      throw new Error(`Only ${frames.length} frames were captured; at least ${MIN_FRAMES} are needed. Hold the window open a little longer.`);
    }

    const meta: FramesMeta = {
      session_id: deps.sessionId,
      client_request_id: clientRequestId,
      source: deps.source.kind,
      fps: capture.fps,
      frame_timestamps_ms: frames.map((f) => f.t_ms),
      top_k: TOP_K,
      store_landmarks: deps.storeLandmarks ?? false,
      ...(capture.sourceResolution ? { source_resolution: capture.sourceResolution } : {}),
    };

    const requestSent = now();
    const { result, payloadBytes } = await recognizeFrames(
      deps.client,
      meta,
      frames,
      deps.requestTimeoutMs ?? REQUEST_TIMEOUT_MS,
    );
    const responseReceived = now();
    deps.onResult?.(result);

    const ttsStart = await deps.speak(result.speak_text);

    const latency: LatencyReport = {
      request_id: result.request_id,
      client_request_id: clientRequestId,
      session_id: deps.sessionId,
      source: deps.source.kind,
      mode: 'push',
      capture_start_ms_epoch: captureStart,
      capture_end_ms_epoch: captureEnd,
      request_sent_ms_epoch: requestSent,
      response_received_ms_epoch: responseReceived,
      frame_count: frames.length,
      ...(ttsStart !== undefined ? { tts_start_ms_epoch: ttsStart } : {}),
      ...(payloadBytes !== undefined ? { payload_bytes: payloadBytes } : {}),
      ...(deps.network ? { network: deps.network } : {}),
    };

    const telemetry = reportLatency(deps.client, latency).catch((e: unknown) => {
      console.warn('Latency telemetry failed:', e);
    });

    return { result, latency, fps: capture.fps, telemetry };
  } finally {
    await capture.cleanup?.();
  }
}
