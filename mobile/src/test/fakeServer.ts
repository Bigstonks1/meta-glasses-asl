import type { LatencyReport, RecognitionResult } from '../api/client';

export const RESULT: RecognitionResult = {
  request_id: 'req-1',
  client_request_id: 'c-1',
  status: 'recognized',
  predictions: [
    { gloss_id: 3, gloss: 'THANKYOU', english: 'thank you', score: 0.82 },
    { gloss_id: 7, gloss: 'PLEASE', english: 'please', score: 0.09 },
    { gloss_id: 9, gloss: 'SORRY', english: 'sorry', score: 0.04 },
  ],
  speak_text: 'thank you',
  hands_detected_ratio: 0.9,
  model_id: 'test-model',
  timings: { total_server_ms: 120 },
};

export type Call = { method: string; path: string; headers: Headers; body: unknown };

/** A fetch stand-in that records requests and answers like the contract says. */
export function fakeServer(opts: { result?: RecognitionResult; healthStatus?: number } = {}) {
  const calls: Call[] = [];
  const fetchImpl = async (input: RequestInfo | URL, init?: RequestInit): Promise<Response> => {
    const req = input instanceof Request ? input : new Request(input, init);
    const path = new URL(req.url).pathname;
    const type = req.headers.get('content-type') ?? '';
    let body: unknown;
    if (req.method === 'POST' && type.includes('application/json')) body = await req.json();
    if (req.method === 'POST' && type.includes('multipart/form-data')) {
      // Records the multipart `meta` part. RN's FormData type has no get(); Node's (undici) has.
      const form = (await req.clone().formData()) as unknown as { get(name: string): unknown };
      body = { meta: JSON.parse(String(form.get('meta'))) };
    }
    calls.push({ method: req.method, path, headers: req.headers, body });

    const json = (status: number, data: unknown) =>
      new Response(JSON.stringify(data), { status, headers: { 'Content-Type': 'application/json' } });

    if (path === '/v1/health') {
      return opts.healthStatus
        ? json(opts.healthStatus, { code: opts.healthStatus === 401 ? 'unauthorized' : 'internal', message: 'boom' })
        : json(200, { status: 'ok', model_loaded: true, api_version: '1.0.0' });
    }
    if (path === '/v1/model') {
      return json(200, {
        model_id: 'test-model',
        architecture: 'other',
        num_classes: 250,
        num_frames: 32,
        keypoint_set: 'hands_pose_lips',
        confidence_threshold: 0.55,
      });
    }
    if (path === '/v1/recognize/frames') return json(200, opts.result ?? RESULT);
    if (path === '/v1/telemetry/latency') return new Response(null, { status: 204 });
    if (path === '/v1/sessions' && req.method === 'POST') {
      const window = (body as { mode?: string }).mode === 'window';
      return json(201, {
        session_id: 'sess-1',
        model_id: 'test-model',
        mode: window ? 'window' : 'stream',
        idle_timeout_s: 10,
        max_session_s: 120,
        max_chunk_frames: 45,
        recommended_chunk_ms: window ? 10 : 2000,
      });
    }
    if (path === '/v1/sessions/sess-1/recognize') return json(200, opts.result ?? RESULT);
    const chunk = { session_id: 'sess-1', request_id: 'chunk-1', segments: [], signing: false, model_id: 'test-model', timings: { total_server_ms: 50 } };
    if (path === '/v1/sessions/sess-1/frames') return json(200, chunk);
    if (path === '/v1/sessions/sess-1/landmarks') return json(200, chunk);
    if (path === '/v1/recognize/landmarks') return json(200, opts.result ?? RESULT);
    if (path === '/v1/sessions/sess-1' && req.method === 'DELETE') return json(200, chunk);
    if (path.startsWith('/v1/sessions/')) return json(404, { code: 'session_not_found', message: 'Session not found' });
    return json(404, { code: 'bad_request', message: 'not found' });
  };
  return {
    calls,
    fetch: fetchImpl as typeof fetch,
    latencyReports: () => calls.filter((c) => c.path === '/v1/telemetry/latency').map((c) => c.body as LatencyReport),
  };
}
