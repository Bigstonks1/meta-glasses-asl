import {
  type ApiClient,
  createStreamSession,
  endStreamSession,
  type FramesMeta,
  type LatencyReport,
  type RecognitionResult,
  reportLatency,
  type StreamSession,
  type StreamSessionRequest,
} from '../../api/client';
import type { Frame, FrameSource, StreamInfo } from '../../sources/types';
import { TARGET_FPS } from '../../sources/types';
import { chunkFps } from '../stream/streamController';
import { httpChannel, type OpenChannel, type SessionChannel } from '../../api/sessionChannel';
import { jpegUploader, type Uploader } from './uploader';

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

/** Who keeps a window session: the server (default), or the phone when it recognizes the sign itself. */
export type Sessions = {
  create(request: StreamSessionRequest, timeoutMs: number): Promise<StreamSession>;
  /** Abandons a session that was created but not used. Never throws. */
  drop(session: StreamSession): void;
};

export function serverSessions(client: ApiClient): Sessions {
  return {
    create: (request, timeoutMs) => createStreamSession(client, request, timeoutMs),
    drop: (s) => void endStreamSession(client, s.session_id).catch(() => {}),
  };
}

/** Thrown when the source cannot stream frames during the window; nothing was sent. */
class StreamUnavailableError extends Error {}

/** Thrown when the window was cancelled; nothing was sent. */
export class CancelledError extends Error {
  constructor() {
    super('Listening was cancelled. Nothing was sent.');
  }
}

export type RecognitionDeps<F extends Frame = Frame> = {
  client: ApiClient;
  source: FrameSource<F>;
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
  /** How a window session's chunks travel once it exists (Settings.transport). Default: HTTP. */
  channel?: OpenChannel;
  /** Where window sessions live. Default: the server. */
  sessions?: Sessions;
  /** Where latency telemetry goes. Default: POST to the server. */
  reportLatency?: (report: LatencyReport) => Promise<void>;
  /** Called once the source is capturing (after camera start-up), when the window's clock starts. */
  onWindowOpen?: () => void;
  /** Called once the window is closed and frames are being sent. */
  onSending?: () => void;
  /** Called as soon as the server answers, before speech starts. */
  onResult?: (result: RecognitionResult) => void;
};

/** Deps for a source whose frames go to the server through `uploader` (JPEGs or device landmarks). */
export type UploadDeps<F extends Frame> = RecognitionDeps<F> & {
  uploader: Uploader<F>;
  /** Runs after the answer is spoken, before the frames are released (debug compare). Errors are logged only. */
  afterAnswer?: (frames: F[]) => Promise<void>;
};

async function runAfterAnswer<F extends Frame>(deps: UploadDeps<F>, frames: F[]): Promise<void> {
  await deps.afterAnswer?.(frames).catch((e: unknown) => console.warn('After-answer step failed:', e));
}

export type RecognitionOutcome = {
  result: RecognitionResult;
  latency: LatencyReport;
  /** Capture rate sent in the meta (measured for phone_camera). */
  fps: number;
  /** Resolves when telemetry has been reported (or failed; failures are logged, not thrown). */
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

function tooFewFrames(n: number): Error {
  return new Error(`Only ${n} frames were captured; at least ${MIN_FRAMES} are needed. Hold the window open a little longer.`);
}

/**
 * One push-to-recognize cycle: open the window until `stopRequested` resolves
 * or MAX_WINDOW_MS passes, speak `speak_text`, report latency. Frames go to the
 * server while the window is open (recognizeDuringCapture); a source that
 * cannot stream sends them all once it closes (recognizeAfterCapture). If
 * `stopRequested` resolves with 'cancel', nothing is classified and this
 * rejects with CancelledError.
 */
export function runRecognition(deps: RecognitionDeps, stopRequested: Promise<StopReason | void>): Promise<RecognitionOutcome> {
  return runRecognitionWith({ ...deps, uploader: jpegUploader }, stopRequested);
}

/** runRecognition for any uploader, e.g. device landmarks (FR13). */
export async function runRecognitionWith<F extends Frame>(
  deps: UploadDeps<F>,
  stopRequested: Promise<StopReason | void>,
): Promise<RecognitionOutcome> {
  try {
    return await duringCapture(deps, stopRequested);
  } catch (e) {
    if (!(e instanceof StreamUnavailableError)) throw e;
    console.warn(`Frames go to the server after the window closes: ${e.message}`);
    return afterCapture(deps, stopRequested);
  }
}

/**
 * Opens a window session (contract 1.3) and sends the frames as chunks while the
 * window is open, so the server extracts landmarks during capture; the last
 * frames go with the request that closes the window. Rejects with
 * StreamUnavailableError, before the window opens, if the source cannot stream.
 */
export function recognizeDuringCapture(deps: RecognitionDeps, stopRequested: Promise<StopReason | void>): Promise<RecognitionOutcome> {
  return duringCapture({ ...deps, uploader: jpegUploader }, stopRequested);
}

async function duringCapture<F extends Frame>(
  deps: UploadDeps<F>,
  stopRequested: Promise<StopReason | void>,
): Promise<RecognitionOutcome> {
  const now = deps.now ?? Date.now;
  const newId = deps.newId ?? (() => Math.random().toString(36).slice(2));
  const clientRequestId = newId();
  const timeoutMs = deps.requestTimeoutMs ?? REQUEST_TIMEOUT_MS;
  const { client, source, uploader } = deps;

  const sessions = deps.sessions ?? serverSessions(client);
  const captureStart = now();
  const sessionRequest = sessions.create(
    {
      client_session_id: deps.sessionId,
      source: source.kind,
      fps: TARGET_FPS,
      top_k: TOP_K,
      mode: 'window',
      store_landmarks: deps.storeLandmarks ?? false,
    },
    timeoutMs,
  );
  sessionRequest.catch(() => {}); // awaited below
  const dropSession = (s: StreamSession) => sessions.drop(s);

  const frames: F[] = []; // every frame handed out; released at the end
  let pending: F[] = [];
  let streamError: Error | undefined;
  let streamFailed: () => void = () => {};
  const failure = new Promise<StopReason>((resolve) => (streamFailed = () => resolve('finish')));
  let info: StreamInfo;
  try {
    info = await source.startStream(
      (frame) => {
        frames.push(frame);
        pending.push(frame);
      },
      (e) => {
        streamError ??= e;
        streamFailed();
      },
    );
  } catch (e) {
    void sessionRequest.then(dropSession, () => {});
    throw new StreamUnavailableError(e instanceof Error ? e.message : String(e));
  }

  let session: StreamSession;
  try {
    session = await sessionRequest;
  } catch (e) {
    await source.stopStream();
    source.releaseFrames(frames);
    throw e;
  }
  let channel: SessionChannel;
  try {
    channel = await (deps.channel ?? httpChannel(client, timeoutMs))(session);
  } catch (e) {
    dropSession(session);
    await source.stopStream();
    source.releaseFrames(frames);
    throw e;
  }
  deps.onWindowOpen?.();

  let seq = 0;
  let payloadBytes: number | undefined = 0;
  const post = async (batch: F[]) => {
    const meta = { seq: seq++, fps: info.fps, frame_timestamps_ms: batch.map((f) => f.t_ms) };
    const sent = await uploader.chunk(channel, meta, batch);
    payloadBytes = sent.payloadBytes === undefined || payloadBytes === undefined ? undefined : payloadBytes + sent.payloadBytes;
  };
  let inFlight: Promise<void> | null = null;
  let chunkError: unknown;
  const sendPending = () => {
    if (inFlight || chunkError !== undefined || pending.length === 0) return;
    inFlight = post(pending.splice(0, session.max_chunk_frames))
      .catch((e: unknown) => {
        chunkError = e;
      })
      .finally(() => {
        inFlight = null;
      });
  };
  const timer = setInterval(sendPending, session.recommended_chunk_ms);

  const reason = await waitForStop(Promise.race([stopRequested, failure]), deps.maxWindowMs ?? MAX_WINDOW_MS);
  const captureEnd = now();
  clearInterval(timer);
  await source.stopStream();

  try {
    if (reason === 'cancel') {
      channel.cancel();
      throw new CancelledError();
    }
    if (streamError) {
      channel.cancel();
      throw streamError;
    }
    deps.onSending?.();
    await inFlight;
    if (chunkError !== undefined) {
      channel.cancel();
      throw chunkError instanceof Error ? chunkError : new Error(String(chunkError));
    }
    if (frames.length < MIN_FRAMES) {
      channel.cancel();
      throw tooFewFrames(frames.length);
    }
    while (pending.length > session.max_chunk_frames) await post(pending.splice(0, session.max_chunk_frames));
    const last = pending.splice(0);

    const requestSent = now();
    const finished = await uploader.finish(
      channel,
      {
        seq,
        client_request_id: clientRequestId,
        fps: chunkFps(frames, info.fps),
        frame_timestamps_ms: last.map((f) => f.t_ms),
        ...(info.sourceResolution ? { source_resolution: info.sourceResolution } : {}),
      },
      last,
    );
    const bytes = finished.payloadBytes === undefined || payloadBytes === undefined ? undefined : payloadBytes + finished.payloadBytes;
    const outcome = await speakAndReport(deps, {
      result: finished.result,
      clientRequestId,
      captureStart,
      captureEnd,
      requestSent,
      responseReceived: now(),
      frameCount: frames.length,
      payloadBytes: bytes,
      fps: chunkFps(frames, info.fps),
    });
    await runAfterAnswer(deps, frames);
    return outcome;
  } finally {
    source.releaseFrames(frames);
  }
}

/** Captures the whole window, then sends every frame in one /v1/recognize/frames request. */
export function recognizeAfterCapture(deps: RecognitionDeps, stopRequested: Promise<StopReason | void>): Promise<RecognitionOutcome> {
  return afterCapture({ ...deps, uploader: jpegUploader }, stopRequested);
}

async function afterCapture<F extends Frame>(
  deps: UploadDeps<F>,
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
    if (frames.length < MIN_FRAMES) throw tooFewFrames(frames.length);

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
    const { result, payloadBytes } = await deps.uploader.whole(
      deps.client,
      meta,
      frames,
      deps.requestTimeoutMs ?? REQUEST_TIMEOUT_MS,
    );
    const outcome = await speakAndReport(deps, {
      result,
      clientRequestId,
      captureStart,
      captureEnd,
      requestSent,
      responseReceived: now(),
      frameCount: frames.length,
      payloadBytes,
      fps: capture.fps,
    });
    await runAfterAnswer(deps, frames);
    return outcome;
  } finally {
    await capture.cleanup?.();
  }
}

type Answered = {
  result: RecognitionResult;
  clientRequestId: string;
  captureStart: number;
  captureEnd: number;
  requestSent: number;
  responseReceived: number;
  frameCount: number;
  payloadBytes?: number;
  fps: number;
};

/** Shows the answer, speaks exactly speak_text, and reports push-mode latency telemetry. */
async function speakAndReport<F extends Frame>(deps: RecognitionDeps<F>, a: Answered): Promise<RecognitionOutcome> {
  deps.onResult?.(a.result);
  const ttsStart = await deps.speak(a.result.speak_text);
  const latency: LatencyReport = {
    request_id: a.result.request_id,
    client_request_id: a.clientRequestId,
    session_id: deps.sessionId,
    source: deps.source.kind,
    mode: 'push',
    capture_start_ms_epoch: a.captureStart,
    capture_end_ms_epoch: a.captureEnd,
    request_sent_ms_epoch: a.requestSent,
    response_received_ms_epoch: a.responseReceived,
    frame_count: a.frameCount,
    ...(ttsStart !== undefined ? { tts_start_ms_epoch: ttsStart } : {}),
    ...(a.payloadBytes !== undefined ? { payload_bytes: a.payloadBytes } : {}),
    ...(deps.network ? { network: deps.network } : {}),
  };
  const send = deps.reportLatency ?? ((report: LatencyReport) => reportLatency(deps.client, report));
  const telemetry = send(latency).catch((e: unknown) => {
    console.warn('Latency telemetry failed:', e);
  });
  return { result: a.result, latency, fps: a.fps, telemetry };
}
