import { fakeServer, RESULT } from '../../test/fakeServer';
import { appendJpeg } from '../appendJpeg';
import {
  ApiError,
  createApiClient,
  createStreamSession,
  endStreamSession,
  getHealth,
  postStreamChunk,
  recognizeFrames,
  reportLatency,
} from '../client';

jest.mock('../appendJpeg', () => ({
  appendJpeg: jest.fn(async () => 1000),
}));

const appendSpy = jest.spyOn(FormData.prototype, 'append');

beforeEach(() => {
  appendSpy.mockClear();
  (appendJpeg as jest.Mock).mockClear();
});

describe('api client', () => {
  it('reads health from the configured server and sends the API key', async () => {
    const server = fakeServer();
    const client = createApiClient({ baseUrl: 'http://10.0.0.5:8000/', apiKey: ' secret ', fetch: server.fetch });

    await expect(getHealth(client)).resolves.toEqual({ status: 'ok', model_loaded: true, api_version: '1.0.0' });
    expect(server.calls[0].path).toBe('/v1/health');
    expect(server.calls[0].headers.get('X-API-Key')).toBe('secret');
  });

  it('omits the API key header when none is set', async () => {
    const server = fakeServer();
    const client = createApiClient({ baseUrl: 'http://localhost:4010', apiKey: '', fetch: server.fetch });
    await getHealth(client);
    expect(server.calls[0].headers.get('X-API-Key')).toBeNull();
  });

  it('turns an error response into a readable message', async () => {
    const server = fakeServer({ healthStatus: 503 });
    const client = createApiClient({ baseUrl: 'http://localhost:4010', fetch: server.fetch });
    await expect(getHealth(client)).rejects.toThrow('boom (HTTP 503)');
  });

  it('maps 401 to a clear API key message with the status attached', async () => {
    const server = fakeServer({ healthStatus: 401 });
    const client = createApiClient({ baseUrl: 'http://localhost:4010', apiKey: 'wrong', fetch: server.fetch });
    const error = await getHealth(client).catch((e: unknown) => e);
    expect(error).toBeInstanceOf(ApiError);
    expect(error).toMatchObject({ status: 401, message: expect.stringContaining('Check the API key in Settings') });
  });

  it('posts frames as multipart with a JSON meta part and one part per frame', async () => {
    const server = fakeServer();
    const client = createApiClient({ baseUrl: 'http://localhost:4010', fetch: server.fetch });
    const meta = { source: 'mock' as const, fps: 15, top_k: 3, store_landmarks: false };
    const frames = Array.from({ length: 8 }, (_, i) => ({ uri: `f${i}.jpg` }));

    const { result, payloadBytes } = await recognizeFrames(client, meta, frames);

    expect(result).toEqual(RESULT);
    expect(payloadBytes).toBe(8000);
    expect(server.calls[0]).toMatchObject({ method: 'POST', path: '/v1/recognize/frames' });
    expect(appendSpy).toHaveBeenCalledWith('meta', JSON.stringify(meta));
    expect(appendJpeg).toHaveBeenCalledTimes(8);
    expect((appendJpeg as jest.Mock).mock.calls[0].slice(1)).toEqual(['frames', 'f0.jpg', 'frame_00.jpg']);
  });

  it('posts a latency report as JSON', async () => {
    const server = fakeServer();
    const client = createApiClient({ baseUrl: 'http://localhost:4010', fetch: server.fetch });
    const report = {
      request_id: 'req-1',
      source: 'mock' as const,
      mode: 'push' as const,
      capture_start_ms_epoch: 1,
      capture_end_ms_epoch: 2,
      request_sent_ms_epoch: 3,
      response_received_ms_epoch: 4,
    };
    await reportLatency(client, report);
    expect(server.latencyReports()).toEqual([report]);
  });

  it('creates, feeds and ends a stream session', async () => {
    const server = fakeServer();
    const client = createApiClient({ baseUrl: 'http://localhost:4010', fetch: server.fetch });

    const session = await createStreamSession(client, { source: 'mock', fps: 15, top_k: 3, store_landmarks: false });
    expect(session.session_id).toBe('sess-1');
    expect(server.calls[0]).toMatchObject({ method: 'POST', path: '/v1/sessions', body: { source: 'mock', fps: 15, top_k: 3 } });

    const meta = { seq: 0, fps: 15, frame_timestamps_ms: [0, 67] };
    const { result, payloadBytes } = await postStreamChunk(client, 'sess-1', meta, [{ uri: 'a.jpg' }, { uri: 'b.jpg' }]);
    expect(result.request_id).toBe('chunk-1');
    expect(payloadBytes).toBe(2000);
    expect(server.calls[1]).toMatchObject({ method: 'POST', path: '/v1/sessions/sess-1/frames' });
    expect(appendSpy).toHaveBeenCalledWith('meta', JSON.stringify(meta));
    expect(appendJpeg).toHaveBeenCalledTimes(2);

    await expect(endStreamSession(client, 'sess-1')).resolves.toMatchObject({ segments: [] });
    expect(server.calls[2]).toMatchObject({ method: 'DELETE', path: '/v1/sessions/sess-1' });
  });

  it('reports an expired stream session as a 404 ApiError', async () => {
    const server = fakeServer();
    const client = createApiClient({ baseUrl: 'http://localhost:4010', fetch: server.fetch });
    const error = await postStreamChunk(client, 'gone', { seq: 0, fps: 15, frame_timestamps_ms: [0] }, [{ uri: 'a.jpg' }]).catch(
      (e: unknown) => e,
    );
    expect(error).toBeInstanceOf(ApiError);
    expect(error).toMatchObject({ status: 404 });
  });
});
