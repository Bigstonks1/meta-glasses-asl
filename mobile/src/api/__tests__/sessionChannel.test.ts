import { ApiError, type StreamSession } from '../client';
import { socketChannel, type SocketLike } from '../sessionChannel';

const SESSION: StreamSession = {
  session_id: 'sess-1',
  recommended_chunk_ms: 500,
  max_chunk_frames: 30,
  max_session_s: 120,
} as StreamSession;

/** A WebSocket the test plays the server for: it sees what the app sent and answers. */
class FakeSocket implements SocketLike {
  static last: FakeSocket;
  sent: (string | ArrayBuffer)[] = [];
  closedWith?: number;
  onopen: (() => void) | null = null;
  onmessage: ((e: { data: unknown }) => void) | null = null;
  onclose: ((e: { code: number; reason: string }) => void) | null = null;
  onerror: (() => void) | null = null;
  constructor(
    readonly url: string,
    readonly protocols?: string | string[],
    readonly options?: { headers?: Record<string, string> },
  ) {
    FakeSocket.last = this;
    setTimeout(() => this.onopen?.(), 0);
  }
  send(data: string | ArrayBuffer) {
    this.sent.push(data);
  }
  close(code = 1000) {
    this.closedWith = code;
  }
  reply(message: object) {
    this.onmessage?.({ data: JSON.stringify(message) });
  }
  drop(code: number) {
    this.onclose?.({ code, reason: '' });
  }
  texts() {
    return this.sent.filter((m): m is string => typeof m === 'string').map((m) => JSON.parse(m) as Record<string, unknown>);
  }
}

const readJpeg = async (uri: string) => new TextEncoder().encode(uri).buffer;
const open = socketChannel({ baseUrl: 'http://10.0.0.5:8001/', apiKey: 'k1', WebSocket: FakeSocket, readJpeg });
const frames = (n: number, from = 0) => Array.from({ length: n }, (_, i) => ({ uri: `f${from + i}.jpg`, t_ms: (from + i) * 66 }));
const chunkResult = (seq: number) => ({ type: 'chunk_result', session_id: 'sess-1', request_id: `r${seq}`, seq, segments: [], signing: false });

test('frames go as a header then one binary message each, and the chunk result comes back', async () => {
  const ch = await open(SESSION);
  const ws = FakeSocket.last;

  const pending = ch.chunk({ seq: 0, fps: 15, frame_timestamps_ms: [0, 66] }, frames(2));
  await new Promise((r) => setTimeout(r, 0));
  ws.reply(chunkResult(0));
  const { result, payloadBytes } = await pending;

  expect(ws.url).toBe('ws://10.0.0.5:8001/v1/sessions/sess-1/ws');
  expect(ws.options?.headers).toEqual({ 'X-API-Key': 'k1' });
  expect(ws.texts()).toEqual([{ type: 'frames', seq: 0, fps: 15, frame_timestamps_ms: [0, 66], count: 2 }]);
  expect(ws.sent.filter((m) => typeof m !== 'string')).toHaveLength(2);
  expect(result).toMatchObject({ seq: 0, request_id: 'r0' });
  expect(result).not.toHaveProperty('type');
  expect(payloadBytes).toBe(12);
});

test('finishing a window sends the last frames, then finish, and returns the result', async () => {
  const ch = await open(SESSION);
  const ws = FakeSocket.last;

  const pending = ch.finishWindow(
    { seq: 1, client_request_id: 'c-1', fps: 15, frame_timestamps_ms: [132], source_resolution: [360, 640] },
    frames(1, 2),
  );
  await new Promise((r) => setTimeout(r, 0));
  ws.reply(chunkResult(1));
  ws.reply({ type: 'result', status: 'recognized', request_id: 'r2', client_request_id: 'c-1', predictions: [] });
  const { result } = await pending;

  expect(ws.texts()).toEqual([
    { type: 'frames', seq: 1, fps: 15, frame_timestamps_ms: [132], count: 1, source_resolution: [360, 640] },
    { type: 'finish', seq: 2, client_request_id: 'c-1' },
  ]);
  expect(result).toMatchObject({ status: 'recognized', client_request_id: 'c-1' });
});

test('ending a stream sends finish and returns the ended message as a chunk result', async () => {
  const ch = await open(SESSION);
  const ws = FakeSocket.last;
  const chunk = ch.chunk({ seq: 0, fps: 15, frame_timestamps_ms: [0] }, frames(1));
  await new Promise((r) => setTimeout(r, 0));
  ws.reply(chunkResult(0));
  await chunk;

  const pending = ch.end();
  ws.reply({ type: 'ended', session_id: 'sess-1', request_id: 'r9', segments: [], signing: false });

  expect(await pending).toMatchObject({ request_id: 'r9', segments: [] });
  expect(ws.texts().at(-1)).toEqual({ type: 'finish', seq: 1 });
});

test('a server error becomes an ApiError with the matching HTTP status', async () => {
  const ch = await open(SESSION);
  const ws = FakeSocket.last;

  const pending = ch.chunk({ seq: 0, fps: 15, frame_timestamps_ms: [0] }, frames(1));
  await new Promise((r) => setTimeout(r, 0));
  ws.reply({ type: 'error', code: 'session_not_found', message: 'Unknown session' });

  await expect(pending).rejects.toEqual(new ApiError('Unknown session', 404));
});

test('the socket closing early rejects whatever is still waiting', async () => {
  const ch = await open(SESSION);
  const ws = FakeSocket.last;

  const pending = ch.chunk({ seq: 0, fps: 15, frame_timestamps_ms: [0] }, frames(1));
  await new Promise((r) => setTimeout(r, 0));
  ws.drop(1006);

  await expect(pending).rejects.toBeInstanceOf(ApiError);
});

test('cancel closes the socket, which ends the session on the server', async () => {
  const ch = await open(SESSION);

  ch.cancel();

  expect(FakeSocket.last.closedWith).toBe(1000);
});
