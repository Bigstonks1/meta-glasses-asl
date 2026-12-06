import {
  ApiError,
  type LatencyReport,
  type Segment,
  type StreamChunkMeta,
  type StreamChunkResult,
  type StreamSession,
  type StreamSessionRequest,
} from '../../api/client';
import type { Frame, FrameSource } from '../../sources/types';
import { TARGET_FPS } from '../../sources/types';

/** The app's own cap on one always-on session (FR12), whatever the server allows. */
export const APP_MAX_SESSION_MS = 120_000;
/** Contract: StreamChunkRequest.frames maxItems. */
const CONTRACT_MAX_CHUNK_FRAMES = 60;
const TOP_K = 3;

export type StreamApi<F extends Frame = Frame> = {
  createSession(body: StreamSessionRequest): Promise<StreamSession>;
  /** Resolves with a null result when there was nothing to send (no body found in any frame). */
  postChunk(
    sessionId: string,
    meta: StreamChunkMeta,
    frames: F[],
  ): Promise<{ result: StreamChunkResult | null; payloadBytes?: number }>;
  endSession(sessionId: string): Promise<StreamChunkResult>;
  reportLatency(report: LatencyReport): Promise<void>;
};

/** Why listening ended: toggle off, app left the foreground, server dropped the session, auto-stop, or a failure. */
export type StopReason = 'user' | 'background' | 'expired' | 'timeout' | 'error';

export type TranscriptEntry = { segmentId: string; text: string; status: Segment['status'] };

export type StreamState = {
  phase: 'off' | 'starting' | 'listening' | 'stopping';
  /** The server thinks a sign is in progress (UI cue). */
  signing: boolean;
  /** Signs found this session, in order; `text` is exactly what was spoken. */
  transcript: TranscriptEntry[];
  /** Epoch ms when listening turns itself off. */
  endsAt?: number;
  /** Why the last session ended (shown once it is off). */
  stopReason?: StopReason;
  error?: string;
};

export type StreamDeps<F extends Frame = Frame> = {
  api: StreamApi<F>;
  source: FrameSource<F>;
  /** Queued speech: resolves with the epoch ms speech started (undefined if it never did). */
  speak: (text: string) => Promise<number | undefined>;
  /** App session id for telemetry (LatencyReport.session_id). */
  sessionId: string;
  network?: LatencyReport['network'];
  onChange: (state: StreamState) => void;
  now?: () => number;
  newId?: () => string;
  appMaxSessionMs?: number;
};

export type StreamHandle = {
  /** Stops listening (idempotent); resolves once the server session is deleted. */
  stop(reason?: StopReason, error?: string): Promise<void>;
  /** Resolves when the session has fully ended, for any reason. */
  done: Promise<void>;
};

/** Measured fps of a chunk from its timestamps, clamped to the contract's (0, 60]. */
export function chunkFps(frames: Frame[], fallback: number): number {
  const span = frames.length > 1 ? (frames[frames.length - 1].t_ms - frames[0].t_ms) / 1000 : 0;
  const fps = span > 0 ? (frames.length - 1) / span : fallback;
  return Math.round(Math.min(60, Math.max(0.1, fps)) * 10) / 10;
}

/**
 * Always-on listening (FR12), independent of React. Creates a server session,
 * starts the source's stream, and every `recommended_chunk_ms` sends the frames
 * gathered so far as the next chunk (seq 0, 1, 2, ...; one chunk in flight at a
 * time, no overlap: the server keeps the session's buffer). Each returned
 * segment is added to the transcript, spoken in order through `speak`, and
 * reported as stream-mode latency telemetry.
 *
 * Stops on stop() (toggle off, app background), the auto-stop timer (the
 * shorter of the server's max_session_s and APP_MAX_SESSION_MS), a 404
 * (session expired), or any other error. On a user stop or the timer, frames
 * still buffered go out as a final chunk; otherwise they are dropped unsent.
 * The session is always DELETEd once it exists, and any final segment it
 * returns is spoken. Every frame the source handed out is released (its temp
 * file deleted) after upload or when dropped.
 */
export function startStreamSession<F extends Frame>(deps: StreamDeps<F>): StreamHandle {
  const now = deps.now ?? Date.now;
  const newId = deps.newId ?? (() => Math.random().toString(36).slice(2));
  const { api, source } = deps;

  let state: StreamState = { phase: 'starting', signing: false, transcript: [] };
  const set = (patch: Partial<StreamState>) => {
    state = { ...state, ...patch };
    deps.onChange(state);
  };
  set({});

  let session: StreamSession | null = null;
  let buffer: F[] = [];
  let closed = false; // no more frames are accepted once the last chunk is decided
  let sessionEpoch: number | undefined; // epoch ms of the session clock's t_ms = 0 (first frame)
  let seq = 0;
  let fps = TARGET_FPS;
  let sourceResolution: [number, number] | undefined;
  let inFlight: Promise<void> = Promise.resolve();
  let sending = false;
  let chunkTimer: ReturnType<typeof setInterval> | undefined;
  let stopTimer: ReturnType<typeof setTimeout> | undefined;
  const seen = new Set<string>();
  let started = false; // session created and the source streaming (or failed trying)
  let stopping: Promise<void> | null = null;
  let stopRequested: { reason: StopReason; error?: string } | null = null;
  let finished: () => void = () => {};
  const done = new Promise<void>((resolve) => (finished = resolve));

  const onFrame = (frame: F) => {
    if (closed) {
      source.releaseFrames([frame]);
      return;
    }
    sessionEpoch ??= now() - frame.t_ms;
    buffer.push(frame);
  };

  function handleSegments(result: StreamChunkResult, timing: { sent: number; received: number; frames: number; bytes?: number }) {
    for (const segment of result.segments) {
      if (seen.has(segment.segment_id)) continue;
      seen.add(segment.segment_id);
      set({ transcript: [...state.transcript, { segmentId: segment.segment_id, text: segment.speak_text, status: segment.status }] });
      const epoch = sessionEpoch ?? timing.sent;
      deps
        .speak(segment.speak_text)
        .then((ttsStart) => {
          const report: LatencyReport = {
            request_id: result.request_id,
            session_id: deps.sessionId,
            source: source.kind,
            mode: 'stream',
            segment_id: segment.segment_id,
            capture_start_ms_epoch: epoch + segment.start_ms,
            // Assumption: sign end on the client clock = session clock origin + segment end_ms.
            capture_end_ms_epoch: epoch + segment.end_ms,
            request_sent_ms_epoch: timing.sent,
            response_received_ms_epoch: timing.received,
            frame_count: timing.frames,
            ...(result.client_request_id ? { client_request_id: result.client_request_id } : {}),
            ...(ttsStart !== undefined ? { tts_start_ms_epoch: ttsStart } : {}),
            ...(timing.bytes !== undefined ? { payload_bytes: timing.bytes } : {}),
            ...(deps.network ? { network: deps.network } : {}),
          };
          return api.reportLatency(report);
        })
        .catch((e: unknown) => console.warn('Latency telemetry failed:', e));
    }
  }

  /** Sends the buffered frames (up to the chunk cap) as the next chunk. */
  async function sendChunk(): Promise<void> {
    if (!session || buffer.length === 0) return;
    const max = Math.min(session.max_chunk_frames, CONTRACT_MAX_CHUNK_FRAMES);
    const frames = buffer.slice(0, max);
    buffer = buffer.slice(frames.length);
    const clientRequestId = newId();
    const meta: StreamChunkMeta = {
      seq: seq++,
      client_request_id: clientRequestId,
      fps: chunkFps(frames, fps),
      frame_timestamps_ms: frames.map((f) => f.t_ms),
      ...(sourceResolution ? { source_resolution: sourceResolution } : {}),
    };
    const sent = now();
    try {
      const { result, payloadBytes } = await api.postChunk(session.session_id, meta, frames);
      const received = now();
      if (!result) return;
      if (!stopping) set({ signing: result.signing });
      handleSegments(
        { ...result, client_request_id: result.client_request_id ?? clientRequestId },
        { sent, received, frames: frames.length, bytes: payloadBytes },
      );
    } finally {
      source.releaseFrames(frames);
    }
  }

  function tick() {
    if (sending || stopping) return;
    sending = true;
    inFlight = sendChunk()
      .catch((e: unknown) => {
        if (e instanceof ApiError && e.status === 404) {
          void stop('expired');
        } else {
          void stop('error', e instanceof Error ? e.message : String(e));
        }
      })
      .finally(() => {
        sending = false;
      });
  }

  async function shutdown(reason: StopReason, error?: string) {
    clearInterval(chunkTimer);
    clearTimeout(stopTimer);
    set({ phase: 'stopping', signing: false });
    await source.stopStream().catch(() => {});
    await inFlight;
    closed = true;
    // Only a deliberate stop sends what is left; the app leaving the screen or a failure drops it unsent.
    if ((reason === 'user' || reason === 'timeout') && session) {
      await sendChunk().catch((e: unknown) => console.warn('Final chunk failed:', e));
    }
    source.releaseFrames(buffer);
    buffer = [];
    if (session) {
      const id = session.session_id;
      const sent = now();
      try {
        const final = await api.endSession(id);
        handleSegments(final, { sent, received: now(), frames: 0 });
      } catch (e) {
        // 404: already gone (expired). Either way the server drops the buffer on its own timeout.
        console.warn('Ending the stream session failed:', e);
      }
    }
    set({ phase: 'off', signing: false, endsAt: undefined, stopReason: reason, error });
    finished();
  }

  function stop(reason: StopReason = 'user', error?: string): Promise<void> {
    if (stopping) return stopping;
    if (!started) {
      // Still creating the session or starting the camera: start() finishes the stop.
      stopRequested ??= { reason, error };
      return done;
    }
    stopping = shutdown(reason, error);
    return stopping;
  }

  void (async () => {
    try {
      session = await api.createSession({ source: source.kind, fps: TARGET_FPS, top_k: TOP_K, store_landmarks: false, client_session_id: newId() });
      if (!stopRequested) {
        const info = await source.startStream(onFrame, (e) => void stop('error', e.message));
        fps = info.fps;
        sourceResolution = info.sourceResolution;
      }
    } catch (e) {
      stopRequested ??= { reason: 'error', error: e instanceof Error ? e.message : String(e) };
    }
    started = true;
    if (stopRequested) {
      await stop(stopRequested.reason, stopRequested.error);
      return;
    }
    const s = session!;
    const limitMs = Math.min(s.max_session_s * 1000, deps.appMaxSessionMs ?? APP_MAX_SESSION_MS);
    set({ phase: 'listening', endsAt: now() + limitMs });
    chunkTimer = setInterval(tick, s.recommended_chunk_ms);
    stopTimer = setTimeout(() => void stop('timeout'), limitMs);
  })();

  return { stop, done };
}
