import { createApiClient } from '../../../api/client';
import { socketChannel } from '../../../api/sessionChannel';
import { fakeServer } from '../../../test/fakeServer';
import { fakeSocketServer } from '../../../test/fakeSocket';
import { jpegUploader, landmarkUploader } from '../../recognize/uploader';
import { streamApi } from '../useAlwaysListening';

const POSE = Array.from({ length: 33 }, () => [0.5, 0.5, 0, 1]);
const SESSION_BODY = { client_session_id: 'app-1', source: 'mock', fps: 15, top_k: 3, store_landmarks: false } as const;

function setup() {
  const server = fakeServer();
  const client = createApiClient({ baseUrl: 'http://localhost:4010', fetch: server.fetch });
  const ws = fakeSocketServer('stream');
  const open = socketChannel({ baseUrl: 'http://localhost:4010', WebSocket: ws.WebSocket, readJpeg: async () => new ArrayBuffer(8) });
  return { server, client, ws, open };
}

test('a listening session over a WebSocket is created over HTTP, then chunks and the end go over the socket', async () => {
  const { server, client, ws, open } = setup();
  const api = streamApi(client, open, jpegUploader);

  const session = await api.createSession(SESSION_BODY);
  const chunk = await api.postChunk(session.session_id, { seq: 0, fps: 15, frame_timestamps_ms: [0, 66] }, [
    { uri: 'a.jpg', t_ms: 0 },
    { uri: 'b.jpg', t_ms: 66 },
  ]);
  const ended = await api.endSession(session.session_id);

  expect(server.calls.map((c) => `${c.method} ${c.path}`)).toEqual(['POST /v1/sessions']);
  expect(ws.sockets[0].received.map((m) => m.type)).toEqual(['frames', 'finish']);
  expect(chunk.result?.request_id).toBe('ws-chunk');
  expect(ended.request_id).toBe('ws-ended');
});

test('phone landmarks go over the socket as a landmarks message, with no JPEGs', async () => {
  const { client, ws, open } = setup();
  const api = streamApi(client, open, landmarkUploader);
  const frame = (t_ms: number) => ({ uri: `f${t_ms}.jpg`, t_ms, size: [360, 640] as [number, number] });

  const session = await api.createSession(SESSION_BODY);
  const chunk = await api.postChunk(session.session_id, { seq: 0, fps: 15, frame_timestamps_ms: [0, 66] }, [
    { ...frame(0), landmarks: { t_ms: 0, pose: POSE, left_hand: null, right_hand: null } },
    { ...frame(66), landmarks: null },
  ]);

  const [socket] = ws.sockets;
  expect(socket.binary).toBe(0);
  expect(socket.received[0]).toMatchObject({ type: 'landmarks', seq: 0, source_resolution: [360, 640] });
  expect(socket.received[0].frames).toHaveLength(1);
  expect(chunk.result?.request_id).toBe('ws-chunk');
});
