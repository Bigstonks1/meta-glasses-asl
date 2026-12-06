import { createApiClient, type RecognitionResult } from '../../../api/client';
import type { Capture, FrameSource } from '../../../sources/types';
import { fakeServer, RESULT } from '../../../test/fakeServer';
import { describeResult } from '../describeResult';
import { CancelledError, capFrames, recognizeAfterCapture } from '../runRecognition';

jest.mock('../../../api/appendJpeg', () => ({ appendJpeg: jest.fn(async () => 500) }));

const SESSION = '4b7c8a1e-2f3d-4e5f-9a6b-7c8d9e0f1a2b';

function fakeSource(frameCount: number, extra: Partial<Capture> = {}): FrameSource & { started: boolean } {
  const source = {
    kind: 'mock' as const,
    started: false,
    async start() {
      source.started = true;
    },
    async stop(): Promise<Capture> {
      return {
        frames: Array.from({ length: frameCount }, (_, i) => ({ uri: `f${i}.jpg`, t_ms: i * 66 })),
        fps: 15,
        sourceResolution: [480, 640],
        ...extra,
      };
    },
    startStream: async () => ({ fps: 15 }),
    stopStream: async () => {},
    releaseFrames: () => {},
  };
  return source;
}

function tickingClock() {
  let t = 1_700_000_000_000;
  return () => (t += 10);
}

function setup(result?: RecognitionResult) {
  const server = fakeServer({ result });
  const client = createApiClient({ baseUrl: 'http://localhost:4010', fetch: server.fetch });
  const speak = jest.fn(async () => 1_800_000_000_000);
  return { server, client, speak };
}

describe('recognizeAfterCapture', () => {
  it('captures, sends, speaks exactly speak_text, and reports latency', async () => {
    const { server, client, speak } = setup();
    const source = fakeSource(20);
    const onSending = jest.fn();
    const onResult = jest.fn();

    const outcome = await recognizeAfterCapture(
      { client, source, sessionId: SESSION, speak, now: tickingClock(), newId: () => 'c-1', onSending, onResult },
      Promise.resolve(), // wearer tapped stop immediately
    );
    await outcome.telemetry;

    expect(source.started).toBe(true);
    expect(onSending).toHaveBeenCalledTimes(1);
    expect(onResult).toHaveBeenCalledWith(RESULT);
    expect(speak).toHaveBeenCalledWith('thank you');
    expect(outcome.result).toEqual(RESULT);

    const [report] = server.latencyReports();
    expect(report).toEqual(outcome.latency);
    expect(report).toMatchObject({
      request_id: 'req-1',
      client_request_id: 'c-1',
      session_id: SESSION,
      source: 'mock',
      frame_count: 20,
      payload_bytes: 10000,
      tts_start_ms_epoch: 1_800_000_000_000,
    });
    // Timestamps are in pipeline order.
    expect(report.capture_start_ms_epoch).toBeLessThan(report.capture_end_ms_epoch);
    expect(report.capture_end_ms_epoch).toBeLessThan(report.request_sent_ms_epoch);
    expect(report.request_sent_ms_epoch).toBeLessThan(report.response_received_ms_epoch);
  });

  it('speaks the server fallback phrase for low confidence, not a guess', async () => {
    const low: RecognitionResult = {
      ...RESULT,
      status: 'low_confidence',
      speak_text: "Sorry, I didn't catch that.",
      predictions: [{ ...RESULT.predictions[0], score: 0.31 }],
    };
    const { client, speak } = setup(low);
    const outcome = await recognizeAfterCapture(
      { client, source: fakeSource(10), sessionId: SESSION, speak },
      Promise.resolve(),
    );
    expect(speak).toHaveBeenCalledWith("Sorry, I didn't catch that.");
    expect(describeResult(outcome.result)).toBe('Not confident enough to name a sign.');
    await outcome.telemetry;
  });

  it('closes the window on its own after maxWindowMs', async () => {
    const { client, speak } = setup();
    const never = new Promise<void>(() => {});
    const t0 = Date.now();
    const outcome = await recognizeAfterCapture(
      { client, source: fakeSource(10), sessionId: SESSION, speak, maxWindowMs: 50 },
      never,
    );
    expect(Date.now() - t0).toBeGreaterThanOrEqual(45);
    expect(outcome.latency.capture_end_ms_epoch - outcome.latency.capture_start_ms_epoch).toBeGreaterThanOrEqual(45);
    await outcome.telemetry;
  });

  it('omits tts_start when speech never started', async () => {
    const { client } = setup();
    const outcome = await recognizeAfterCapture(
      { client, source: fakeSource(10), sessionId: SESSION, speak: async () => undefined },
      Promise.resolve(),
    );
    expect(outcome.latency).not.toHaveProperty('tts_start_ms_epoch');
    await outcome.telemetry;
  });

  it('refuses to send fewer than 8 frames and still cleans up', async () => {
    const { server, client, speak } = setup();
    const cleanup = jest.fn(async () => {});
    await expect(
      recognizeAfterCapture({ client, source: fakeSource(3, { cleanup }), sessionId: SESSION, speak }, Promise.resolve()),
    ).rejects.toThrow('Only 3 frames were captured');
    expect(server.calls).toHaveLength(0);
    expect(cleanup).toHaveBeenCalled();
  });

  it('does not fail the recognition when telemetry fails', async () => {
    const { speak } = setup();
    const warn = jest.spyOn(console, 'warn').mockImplementation(() => {});
    const failing = createApiClient({
      baseUrl: 'http://localhost:4010',
      fetch: (async (input: Request) =>
        new URL(input.url).pathname === '/v1/telemetry/latency'
          ? Promise.reject(new TypeError('offline'))
          : fakeServer().fetch(input)) as typeof fetch,
    });
    const outcome = await recognizeAfterCapture(
      { client: failing, source: fakeSource(10), sessionId: SESSION, speak },
      Promise.resolve(),
    );
    await outcome.telemetry;
    expect(outcome.result.speak_text).toBe('thank you');
    expect(warn).toHaveBeenCalled();
    warn.mockRestore();
  });
});

describe('recognizeAfterCapture robustness', () => {
  it('labels telemetry with the network when one is set', async () => {
    const { server, client, speak } = setup();
    const outcome = await recognizeAfterCapture(
      { client, source: fakeSource(10), sessionId: SESSION, speak, network: 'hotspot' },
      Promise.resolve('finish'),
    );
    await outcome.telemetry;
    expect(server.latencyReports()[0]).toMatchObject({ network: 'hotspot', session_id: SESSION });
  });

  it('asks the server to store landmarks only when test-set recording is on', async () => {
    const metas: unknown[] = [];
    const server = fakeServer();
    const fetch = async (input: RequestInfo | URL, init?: RequestInit) => {
      const req = input instanceof Request ? input : new Request(input, init);
      if (new URL(req.url).pathname === '/v1/recognize/frames') {
        // RN's FormData type has no get(); the Node (undici) object the test runs on does.
        const form = (await req.clone().formData()) as unknown as { get(name: string): unknown };
        metas.push(JSON.parse(String(form.get('meta'))));
      }
      return server.fetch(req);
    };
    const client = createApiClient({ baseUrl: 'http://localhost:4010', fetch });
    const speak = jest.fn(async () => 1);
    for (const storeLandmarks of [undefined, true]) {
      const outcome = await recognizeAfterCapture(
        { client, source: fakeSource(10), sessionId: SESSION, speak, storeLandmarks },
        Promise.resolve('finish'),
      );
      await outcome.telemetry;
    }
    expect(metas.map((m) => (m as { store_landmarks: boolean }).store_landmarks)).toEqual([false, true]);
  });

  it('drops a cancelled window unsent and cleans up', async () => {
    const { server, client, speak } = setup();
    const cleanup = jest.fn(async () => {});
    const onSending = jest.fn();
    await expect(
      recognizeAfterCapture(
        { client, source: fakeSource(20, { cleanup }), sessionId: SESSION, speak, onSending },
        Promise.resolve('cancel'),
      ),
    ).rejects.toBeInstanceOf(CancelledError);
    expect(server.calls).toHaveLength(0);
    expect(onSending).not.toHaveBeenCalled();
    expect(speak).not.toHaveBeenCalled();
    expect(cleanup).toHaveBeenCalled();
  });

  it('gives up on a server that does not answer, with a clear message', async () => {
    const speak = jest.fn(async () => 1);
    // Never answers; only the abort signal ends the request.
    const hanging = (async (input: Request) =>
      new Promise((_, reject) => input.signal.addEventListener('abort', () => reject(new Error('aborted'))))) as typeof fetch;
    const client = createApiClient({ baseUrl: 'http://localhost:4010', fetch: hanging });
    await expect(
      recognizeAfterCapture(
        { client, source: fakeSource(10), sessionId: SESSION, speak, requestTimeoutMs: 30 },
        Promise.resolve(),
      ),
    ).rejects.toThrow(/The server took more than .* to answer/);
    expect(speak).not.toHaveBeenCalled();
  });

  it('reports an unreachable server', async () => {
    const speak = jest.fn(async () => 1);
    const offline = (async () => Promise.reject(new TypeError('Network request failed'))) as typeof fetch;
    const client = createApiClient({ baseUrl: 'http://localhost:4010', fetch: offline });
    await expect(
      recognizeAfterCapture({ client, source: fakeSource(10), sessionId: SESSION, speak }, Promise.resolve()),
    ).rejects.toThrow('Could not reach the server');
    expect(speak).not.toHaveBeenCalled();
  });
});

describe('capFrames', () => {
  it('keeps at most 90 frames, evenly spaced and in order', () => {
    const frames = Array.from({ length: 180 }, (_, i) => i);
    const capped = capFrames(frames);
    expect(capped).toHaveLength(90);
    expect(capped[0]).toBe(0);
    expect(capped[1]).toBe(2);
    expect(capped[89]).toBe(178);
  });
});
