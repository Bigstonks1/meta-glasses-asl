import createClient from 'openapi-fetch';

import { appendJpeg } from './appendJpeg';
import type { components, paths } from './schema';

export type Health = components['schemas']['Health'];
export type ModelInfo = components['schemas']['ModelInfo'];
export type FramesMeta = components['schemas']['FramesMeta'];
export type RecognitionResult = components['schemas']['RecognitionResult'];
export type Prediction = components['schemas']['Prediction'];
export type LatencyReport = components['schemas']['LatencyReport'];
export type FrameSourceKind = components['schemas']['FrameSource'];

export type ApiClient = ReturnType<typeof createApiClient>;

export function createApiClient(opts: { baseUrl: string; apiKey?: string; fetch?: typeof fetch }) {
  const apiKey = opts.apiKey?.trim();
  return createClient<paths>({
    baseUrl: opts.baseUrl.trim().replace(/\/+$/, ''),
    headers: apiKey ? { 'X-API-Key': apiKey } : undefined,
    fetch: opts.fetch,
  });
}

/** An HTTP error from the server; `status` lets the UI react to 401 etc. */
export class ApiError extends Error {
  constructor(
    message: string,
    readonly status: number,
  ) {
    super(message);
  }
}

/** Turns an openapi-fetch error body (or a thrown error) into one readable line. */
export function describeError(error: unknown, status?: number): string {
  if (status === 401) return 'The server rejected the API key. Check the API key in Settings.';
  if (error && typeof error === 'object' && 'message' in error && typeof error.message === 'string') {
    return status ? `${error.message} (HTTP ${status})` : error.message;
  }
  return status ? `Server returned HTTP ${status}` : 'Could not reach the server';
}

/** Runs `fn` with an AbortSignal that fires after `ms`; the timer is always cleared. */
async function withTimeout<T>(ms: number, fn: (signal: AbortSignal) => Promise<T>): Promise<T> {
  const controller = new AbortController();
  const timer = setTimeout(() => controller.abort(), ms);
  try {
    return await fn(controller.signal);
  } catch {
    // fetch only rejects on network failure or abort; HTTP errors come back as { error }.
    throw new Error(
      controller.signal.aborted
        ? `The server took more than ${Math.round(ms / 1000)} s to answer. Check that it is still running.`
        : 'Could not reach the server. Check the address in Settings and that the phone is on the same network.',
    );
  } finally {
    clearTimeout(timer);
  }
}

export async function getHealth(client: ApiClient, timeoutMs = 4000): Promise<Health> {
  const { data, error, response } = await withTimeout(timeoutMs, (signal) => client.GET('/v1/health', { signal }));
  if (!data) throw new ApiError(describeError(error, response.status), response.status);
  return data;
}

export async function getModel(client: ApiClient, timeoutMs = 4000): Promise<ModelInfo> {
  const { data, error, response } = await withTimeout(timeoutMs, (signal) => client.GET('/v1/model', { signal }));
  if (!data) throw new ApiError(describeError(error, response.status), response.status);
  return data;
}

export type FrameUpload = { uri: string };

/** POST /v1/recognize/frames as multipart: one `meta` JSON part plus one `frames` part per JPEG. */
export async function recognizeFrames(
  client: ApiClient,
  meta: FramesMeta,
  frames: FrameUpload[],
  timeoutMs = 20000,
): Promise<{ result: RecognitionResult; payloadBytes?: number }> {
  const form = new FormData();
  form.append('meta', JSON.stringify(meta));
  let payloadBytes: number | undefined = 0;
  for (let i = 0; i < frames.length; i++) {
    const bytes = await appendJpeg(form, 'frames', frames[i].uri, `frame_${String(i).padStart(2, '0')}.jpg`);
    payloadBytes = bytes === undefined || payloadBytes === undefined ? undefined : payloadBytes + bytes;
  }
  const { data, error, response } = await withTimeout(timeoutMs, (signal) =>
    client.POST('/v1/recognize/frames', {
      // The typed body documents the shape; the serializer sends the prebuilt multipart form.
      body: { meta, frames: frames.map((f) => f.uri) },
      bodySerializer: () => form,
      signal,
    }),
  );
  if (!data) throw new ApiError(describeError(error, response.status), response.status);
  return { result: data, payloadBytes };
}

export async function reportLatency(client: ApiClient, report: LatencyReport): Promise<void> {
  const { error, response } = await withTimeout(5000, (signal) =>
    client.POST('/v1/telemetry/latency', { body: report, signal }),
  );
  if (!response.ok) throw new ApiError(describeError(error, response.status), response.status);
}
