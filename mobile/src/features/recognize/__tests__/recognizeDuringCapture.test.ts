import { createApiClient, type WindowFinishMeta } from '../../../api/client';
import type { Capture, Frame, FrameSource } from '../../../sources/types';
import { socketChannel } from '../../../api/sessionChannel';
import { fakeServer } from '../../../test/fakeServer';
import { fakeSocketServer } from '../../../test/fakeSocket';
import { CancelledError, runRecognition } from '../runRecognition';

jest.mock('../../../api/appendJpeg', () => ({ appendJpeg: jest.fn(async () => 500) }));

const SESSION = '4b7c8a1e-2f3d-4e5f-9a6b-7c8d9e0f1a2b';

/** A source the test feeds: emit(n) hands out the next n frames, 66 ms apart. */
function streamingSource(opts: { canStream?: boolean; batchFrames?: number } = {}) {
  let onFrame: ((frame: Frame) => void) | undefined;
  let next = 0;
  const released: Frame[] = [];
  const source = {
    kind: 'mock' as const,
    released,
    async start() {},
    async stop(): Promise<Capture> {
      const n = opts.batchFrames ?? 0;
      return { frames: Array.from({ length: n }, (_, i) => ({ uri: `b${i}.jpg`, t_ms: i * 66 })), fps: 15 };
    },
    async startStream(handler: (frame: Frame) => void) {
      if (opts.canStream === false) throw new Error('this build cannot export stream frames');
      onFrame = handler;
      return { fps: 15, sourceResolution: [360, 640] as [number, number] };
    },
    async stopStream() {
      onFrame = undefined;
    },
    releaseFrames(frames: Frame[]) {
      released.push(...frames);
    },
    emit(n: number) {
      for (let i = 0; i < n; i++, next++) onFrame?.({ uri: `f${next}.jpg`, t_ms: next * 66 });
    },
  } satisfies FrameSource & Record<string, unknown>;
  return source;
}

async function until(check: () => boolean) {
  for (let i = 0; i < 200 && !check(); i++) await new Promise((r) => setTimeout(r, 5));
  if (!check()) throw new Error('condition not met');
}

function setup() {
  const server = fakeServer();
  const client = createApiClient({ baseUrl: 'http://localhost:4010', fetch: server.fetch });
  const speak = jest.fn(async () => 1_800_000_000_000);
  const paths = () => server.calls.map((c) => `${c.method} ${c.path}`);
  return { server, client, speak, paths };
}

function deferredStop() {
  let stop: (reason: 'finish' | 'cancel') => void = () => {};
  const stopped = new Promise<'finish' | 'cancel'>((resolve) => (stop = resolve));
  return { stopped, stop };
}

describe('runRecognition with a streaming source', () => {
  it('sends frames while the window is open, and the rest with the request that closes it', async () => {
    const { server, client, speak, paths } = setup();
    const source = streamingSource();
    const { stopped, stop } = deferredStop();

    const run = runRecognition({ client, source, sessionId: SESSION, speak, newId: () => 'c-1' }, stopped);
    await until(() => paths().includes('POST /v1/sessions'));
    source.emit(10);
    await until(() => paths().includes('POST /v1/sessions/sess-1/frames'));
    source.emit(5);
    stop('finish');
    const outcome = await run;
    await outcome.telemetry;

    expect(server.calls[0].body).toMatchObject({ mode: 'window', client_session_id: SESSION, store_landmarks: false });
    const sent = server.calls.filter((c) => c.path.startsWith('/v1/sessions/sess-1/'));
    expect(sent.at(-1)?.path).toBe('/v1/sessions/sess-1/recognize');
    const metas = sent.map((c) => (c.body as { meta: WindowFinishMeta }).meta);
    expect(metas.map((m) => m.seq)).toEqual(metas.map((_, i) => i));
    expect(metas.flatMap((m) => m.frame_timestamps_ms)).toEqual(Array.from({ length: 15 }, (_, i) => i * 66));
    expect(speak).toHaveBeenCalledWith('thank you');
    expect(server.latencyReports()[0]).toMatchObject({ request_id: 'req-1', mode: 'push', frame_count: 15 });
    expect(source.released).toHaveLength(15);
  });

  it('sends the window over one WebSocket when the transport is WebSocket', async () => {
    const { client, speak, paths } = setup();
    const ws = fakeSocketServer('window');
    const channel = socketChannel({ baseUrl: 'http://localhost:4010', WebSocket: ws.WebSocket, readJpeg: async () => new ArrayBuffer(500) });
    const source = streamingSource();
    const { stopped, stop } = deferredStop();

    const run = runRecognition({ client, source, sessionId: SESSION, speak, channel, newId: () => 'c-1' }, stopped);
    await until(() => ws.sockets.length === 1);
    source.emit(10);
    await until(() => ws.sockets[0].binary > 0);
    source.emit(5);
    stop('finish');
    const outcome = await run;
    await outcome.telemetry;

    const [socket] = ws.sockets;
    expect(socket.url).toBe('ws://localhost:4010/v1/sessions/sess-1/ws');
    expect(socket.binary).toBe(15);
    expect(socket.received.at(-1)).toMatchObject({ type: 'finish', client_request_id: 'c-1' });
    expect(paths().filter((p) => p.includes('sess-1'))).toEqual([]);
    expect(outcome.result.request_id).toBe('ws-result');
    expect(speak).toHaveBeenCalledWith('thank you');
    expect(outcome.latency.payload_bytes).toBe(15 * 500);
    expect(source.released).toHaveLength(15);
  });

  it('cancels the server session and classifies nothing when the window is cancelled', async () => {
    const { client, speak, paths } = setup();
    const source = streamingSource();
    const { stopped, stop } = deferredStop();

    const run = runRecognition({ client, source, sessionId: SESSION, speak }, stopped);
    await until(() => paths().includes('POST /v1/sessions'));
    source.emit(12);
    stop('cancel');

    await expect(run).rejects.toBeInstanceOf(CancelledError);
    await until(() => paths().includes('DELETE /v1/sessions/sess-1'));
    expect(paths()).not.toContain('POST /v1/sessions/sess-1/recognize');
    expect(speak).not.toHaveBeenCalled();
  });

  it('refuses a window of fewer than 8 frames and cancels the server session', async () => {
    const { client, speak, paths } = setup();
    const source = streamingSource();
    const { stopped, stop } = deferredStop();

    const run = runRecognition({ client, source, sessionId: SESSION, speak }, stopped);
    await until(() => paths().includes('POST /v1/sessions'));
    source.emit(5);
    stop('finish');

    await expect(run).rejects.toThrow('Only 5 frames were captured');
    await until(() => paths().includes('DELETE /v1/sessions/sess-1'));
  });

  it('sends everything after the window closes when the source cannot stream', async () => {
    const { client, speak, paths } = setup();
    const warn = jest.spyOn(console, 'warn').mockImplementation(() => {});
    const source = streamingSource({ canStream: false, batchFrames: 12 });

    const outcome = await runRecognition({ client, source, sessionId: SESSION, speak }, Promise.resolve('finish'));
    await outcome.telemetry;

    expect(paths()).toContain('POST /v1/recognize/frames');
    expect(outcome.latency.frame_count).toBe(12);
    await until(() => paths().includes('DELETE /v1/sessions/sess-1'));
    warn.mockRestore();
  });
});
