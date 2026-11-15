import { ApiError, type Segment, type StreamChunkResult } from '../../../api/client';
import type { Frame, FrameSource } from '../../../sources/types';
import { type StreamDeps, type StreamState, startStreamSession } from '../streamController';

const SESSION = {
  session_id: 'sess-1',
  model_id: 'm',
  idle_timeout_s: 10,
  max_session_s: 120,
  max_chunk_frames: 45,
  recommended_chunk_ms: 2000,
};

const segment = (id: string, text: string, start: number, end: number, status: Segment['status'] = 'recognized'): Segment => ({
  segment_id: id,
  start_ms: start,
  end_ms: end,
  status,
  predictions: [],
  speak_text: text,
});

const chunkResult = (segments: Segment[] = [], signing = false): StreamChunkResult => ({
  session_id: 'sess-1',
  request_id: `req-${Math.random()}`,
  segments,
  signing,
  model_id: 'm',
  timings: { total_server_ms: 50 },
});

function fakeSource() {
  let onFrame: (f: Frame) => void = () => {};
  let onError: (e: Error) => void = () => {};
  let t = 0;
  const released: string[] = [];
  const source = {
    kind: 'mock' as const,
    start: jest.fn(),
    stop: jest.fn(),
    startStream: jest.fn(async (f: (frame: Frame) => void, e: (err: Error) => void) => {
      onFrame = f;
      onError = e;
      return { fps: 15, sourceResolution: [480, 640] as [number, number] };
    }),
    stopStream: jest.fn(async () => {}),
    releaseFrames: jest.fn((frames: Frame[]) => released.push(...frames.map((f) => f.uri))),
  };
  return {
    source: source as unknown as FrameSource & typeof source,
    released,
    /** Emits `n` frames 67 ms apart on the session clock. */
    emit(n: number) {
      for (let i = 0; i < n; i++) {
        onFrame({ uri: `f${t}.jpg`, t_ms: t });
        t += 67;
      }
    },
    fail: (message: string) => onError(new Error(message)),
  };
}

function setup(opts: { chunks?: (StreamChunkResult | Error)[]; final?: StreamChunkResult; session?: typeof SESSION } = {}) {
  const chunks = [...(opts.chunks ?? [])];
  const api = {
    createSession: jest.fn(async () => opts.session ?? SESSION),
    postChunk: jest.fn(async () => {
      const next = chunks.shift() ?? chunkResult();
      if (next instanceof Error) throw next;
      return { result: next, payloadBytes: 1234 };
    }),
    endSession: jest.fn(async () => opts.final ?? chunkResult()),
    reportLatency: jest.fn(async () => {}),
  };
  const spoken: string[] = [];
  const speak = jest.fn(async (text: string) => {
    spoken.push(text);
    return Date.now();
  });
  const src = fakeSource();
  const states: StreamState[] = [];
  const deps: StreamDeps = {
    api,
    source: src.source,
    speak,
    sessionId: 'app-session',
    network: 'wifi',
    onChange: (s) => states.push(s),
    now: () => Date.now(),
  };
  const last = () => states[states.length - 1];
  return { api, speak, spoken, src, states, last, deps };
}

beforeEach(() => {
  jest.useFakeTimers({ now: 1_700_000_000_000 });
  jest.spyOn(console, 'warn').mockImplementation(() => {});
});
afterEach(() => {
  jest.useRealTimers();
  jest.restoreAllMocks();
});

describe('stream controller', () => {
  it('creates a session, then sends one chunk per recommended_chunk_ms with increasing seq', async () => {
    const t = setup();
    const handle = startStreamSession(t.deps);
    await jest.advanceTimersByTimeAsync(0);
    expect(t.api.createSession).toHaveBeenCalledWith(expect.objectContaining({ source: 'mock', fps: 15, top_k: 3 }));
    expect(t.last()).toMatchObject({ phase: 'listening', endsAt: 1_700_000_000_000 + 120_000 });

    t.src.emit(30);
    await jest.advanceTimersByTimeAsync(2000);
    t.src.emit(30);
    await jest.advanceTimersByTimeAsync(2000);

    expect(t.api.postChunk).toHaveBeenCalledTimes(2);
    const [id0, meta0, frames0] = t.api.postChunk.mock.calls[0] as unknown as [string, { seq: number; frame_timestamps_ms: number[]; fps: number; source_resolution: number[] }, Frame[]];
    const meta1 = (t.api.postChunk.mock.calls[1] as unknown as [string, typeof meta0])[1];
    expect(id0).toBe('sess-1');
    expect(meta0.seq).toBe(0);
    expect(meta1.seq).toBe(1);
    expect(frames0).toHaveLength(30);
    expect(meta0.frame_timestamps_ms[0]).toBe(0);
    expect(meta1.frame_timestamps_ms[0]).toBe(30 * 67); // session clock continues, no reset per chunk
    expect(meta0.fps).toBeCloseTo(14.9, 1);
    expect(meta0.source_resolution).toEqual([480, 640]);
    expect(t.src.released).toHaveLength(60); // each chunk's frames deleted after upload

    await handle.stop();
  });

  it('caps a chunk at max_chunk_frames and sends the rest in the next one', async () => {
    const t = setup({ session: { ...SESSION, max_chunk_frames: 20 } });
    const handle = startStreamSession(t.deps);
    await jest.advanceTimersByTimeAsync(0);
    t.src.emit(30);
    await jest.advanceTimersByTimeAsync(2000);
    await jest.advanceTimersByTimeAsync(2000);
    const sizes = t.api.postChunk.mock.calls.map((c) => (c as unknown as [string, unknown, Frame[]])[2].length);
    expect(sizes).toEqual([20, 10]);
    await handle.stop();
  });

  it('speaks segments in order, keeps a transcript, and reports stream-mode latency per segment', async () => {
    const t = setup({
      chunks: [
        chunkResult([], true),
        chunkResult([segment('s1', 'thank you', 300, 1500), segment('s2', "Sorry, I didn't catch that.", 1800, 2600, 'low_confidence')]),
      ],
    });
    const handle = startStreamSession(t.deps);
    await jest.advanceTimersByTimeAsync(0);
    t.src.emit(30);
    await jest.advanceTimersByTimeAsync(2000);
    expect(t.last().signing).toBe(true);
    t.src.emit(30);
    await jest.advanceTimersByTimeAsync(2000);

    expect(t.spoken).toEqual(['thank you', "Sorry, I didn't catch that."]);
    expect(t.last().signing).toBe(false);
    expect(t.last().transcript).toEqual([
      { segmentId: 's1', text: 'thank you', status: 'recognized' },
      { segmentId: 's2', text: "Sorry, I didn't catch that.", status: 'low_confidence' },
    ]);
    const reports = t.api.reportLatency.mock.calls.map((c) => (c as unknown as [Record<string, unknown>])[0]);
    expect(reports).toHaveLength(2);
    const firstFrameEpoch = 1_700_000_000_000; // the first frame arrived at session start (fake clock)
    expect(reports[0]).toMatchObject({
      mode: 'stream',
      segment_id: 's1',
      session_id: 'app-session',
      source: 'mock',
      network: 'wifi',
      capture_start_ms_epoch: firstFrameEpoch + 300,
      capture_end_ms_epoch: firstFrameEpoch + 1500,
      frame_count: 30,
      payload_bytes: 1234,
    });
    expect(reports[0].tts_start_ms_epoch).toEqual(expect.any(Number));
    expect(reports[1]).toMatchObject({ segment_id: 's2' });
    await handle.stop();
  });

  it('on toggle off: stops the source, sends the leftover frames, DELETEs, and speaks the final segment', async () => {
    const t = setup({ final: chunkResult([segment('s9', 'please', 100, 900)]) });
    const handle = startStreamSession(t.deps);
    await jest.advanceTimersByTimeAsync(0);
    t.src.emit(10);
    await handle.stop('user');

    expect(t.src.source.stopStream).toHaveBeenCalled();
    expect(t.api.postChunk).toHaveBeenCalledTimes(1);
    expect(t.api.endSession).toHaveBeenCalledWith('sess-1');
    expect(t.spoken).toEqual(['please']);
    expect(t.last()).toMatchObject({ phase: 'off', stopReason: 'user' });
    expect(t.src.released).toHaveLength(10);

    // Nothing else is sent afterwards.
    t.src.emit(5);
    await jest.advanceTimersByTimeAsync(10_000);
    expect(t.api.postChunk).toHaveBeenCalledTimes(1);
    expect(t.src.released).toHaveLength(15); // late frames are deleted at once
  });

  it('drops buffered frames unsent when the app leaves the foreground, and still DELETEs', async () => {
    const t = setup();
    const handle = startStreamSession(t.deps);
    await jest.advanceTimersByTimeAsync(0);
    t.src.emit(10);
    await handle.stop('background');
    expect(t.api.postChunk).not.toHaveBeenCalled();
    expect(t.api.endSession).toHaveBeenCalledTimes(1);
    expect(t.src.released).toHaveLength(10);
    expect(t.last()).toMatchObject({ phase: 'off', stopReason: 'background' });
  });

  it('stops when the server says the session expired (404), and still calls DELETE', async () => {
    const t = setup({ chunks: [new ApiError('Session not found (HTTP 404)', 404)] });
    const handle = startStreamSession(t.deps);
    await jest.advanceTimersByTimeAsync(0);
    t.src.emit(10);
    await jest.advanceTimersByTimeAsync(2000);
    await handle.done;
    expect(t.last()).toMatchObject({ phase: 'off', stopReason: 'expired' });
    expect(t.api.endSession).toHaveBeenCalledTimes(1);
    expect(t.src.source.stopStream).toHaveBeenCalled();
    expect(t.src.released).toHaveLength(10);
  });

  it('stops on any other error with its message', async () => {
    const t = setup({ chunks: [new Error('Could not reach the server.')] });
    const handle = startStreamSession(t.deps);
    await jest.advanceTimersByTimeAsync(0);
    t.src.emit(10);
    await jest.advanceTimersByTimeAsync(2000);
    await handle.done;
    expect(t.last()).toMatchObject({ phase: 'off', stopReason: 'error', error: 'Could not reach the server.' });
    expect(t.api.endSession).toHaveBeenCalledTimes(1);
  });

  it('stops when the camera fails mid-stream', async () => {
    const t = setup();
    const handle = startStreamSession(t.deps);
    await jest.advanceTimersByTimeAsync(0);
    t.src.fail('The glasses are too hot to stream.');
    await handle.done;
    expect(t.last()).toMatchObject({ phase: 'off', stopReason: 'error', error: 'The glasses are too hot to stream.' });
    expect(t.api.endSession).toHaveBeenCalledTimes(1);
  });

  it('turns itself off at the shorter of max_session_s and the app cap', async () => {
    const t = setup({ session: { ...SESSION, max_session_s: 300 } });
    const handle = startStreamSession({ ...t.deps, appMaxSessionMs: 120_000 });
    await jest.advanceTimersByTimeAsync(0);
    await jest.advanceTimersByTimeAsync(119_000);
    expect(t.last().phase).toBe('listening');
    await jest.advanceTimersByTimeAsync(1_000);
    await handle.done;
    expect(t.last()).toMatchObject({ phase: 'off', stopReason: 'timeout' });
    expect(t.api.endSession).toHaveBeenCalledTimes(1);

    const short = setup({ session: { ...SESSION, max_session_s: 30 } });
    const h2 = startStreamSession(short.deps);
    await jest.advanceTimersByTimeAsync(30_000);
    await h2.done;
    expect(short.last()).toMatchObject({ stopReason: 'timeout' });
  });

  it('a stop while the session is still being created waits for it, then DELETEs it without streaming', async () => {
    const t = setup();
    let resolve: (s: typeof SESSION) => void = () => {};
    t.api.createSession.mockImplementationOnce(() => new Promise((r) => (resolve = r)));
    const handle = startStreamSession(t.deps);
    const stopped = handle.stop('user');
    resolve(SESSION);
    await stopped;
    expect(t.src.source.startStream).not.toHaveBeenCalled();
    expect(t.api.endSession).toHaveBeenCalledWith('sess-1');
    expect(t.last()).toMatchObject({ phase: 'off', stopReason: 'user' });
  });

  it('reports a failed session start and never calls DELETE for a session that does not exist', async () => {
    const t = setup();
    t.api.createSession.mockRejectedValueOnce(new Error('Not implemented (HTTP 501)'));
    const handle = startStreamSession(t.deps);
    await handle.done;
    expect(t.last()).toMatchObject({ phase: 'off', stopReason: 'error', error: 'Not implemented (HTTP 501)' });
    expect(t.api.endSession).not.toHaveBeenCalled();
  });

  it('DELETEs the session when the camera fails to start', async () => {
    const t = setup();
    t.src.source.startStream.mockRejectedValueOnce(new Error('The glasses are folded.'));
    const handle = startStreamSession(t.deps);
    await handle.done;
    expect(t.api.endSession).toHaveBeenCalledWith('sess-1');
    expect(t.last()).toMatchObject({ stopReason: 'error', error: 'The glasses are folded.' });
  });

  it('never sends two chunks at once', async () => {
    const t = setup();
    let release: () => void = () => {};
    t.api.postChunk.mockImplementationOnce(
      () => new Promise((r) => (release = () => r({ result: chunkResult(), payloadBytes: 1 }))),
    );
    const handle = startStreamSession(t.deps);
    await jest.advanceTimersByTimeAsync(0);
    t.src.emit(10);
    await jest.advanceTimersByTimeAsync(2000);
    t.src.emit(10);
    await jest.advanceTimersByTimeAsync(4000); // two more ticks while the first chunk is in flight
    expect(t.api.postChunk).toHaveBeenCalledTimes(1);
    release();
    await jest.advanceTimersByTimeAsync(2000);
    expect(t.api.postChunk).toHaveBeenCalledTimes(2);
    expect((t.api.postChunk.mock.calls[1] as unknown as [string, { seq: number }])[1].seq).toBe(1);
    await handle.stop();
  });
});
