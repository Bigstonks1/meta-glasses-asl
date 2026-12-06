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
export type StreamSessionRequest = components['schemas']['StreamSessionRequest'];
export type StreamSession = components['schemas']['StreamSession'];
export type StreamChunkMeta = components['schemas']['StreamChunkMeta'];
export type StreamChunkResult = components['schemas']['StreamChunkResult'];
export type WindowFinishMeta = components['schemas']['WindowFinishMeta'];
export type Segment = components['schemas']['Segment'];
export type LandmarkFrame = components['schemas']['LandmarkFrame'];
export type LandmarksRequest = components['schemas']['LandmarksRequest'];
export type StreamLandmarksChunk = components['schemas']['StreamLandmarksChunk'];
export type DebugCompareMeta = components['schemas']['DebugCompareMeta'];
export type DebugCompareResult = components['schemas']['DebugCompareResult'];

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

/** A multipart form with one `meta` JSON part plus one `frames` part per JPEG; also returns the total JPEG bytes. */
async function framesForm(meta: object, frames: FrameUpload[]): Promise<{ form: FormData; payloadBytes?: number }> {
  const form = new FormData();
  form.append('meta', JSON.stringify(meta));
  let payloadBytes: number | undefined = 0;
  for (let i = 0; i < frames.length; i++) {
    const bytes = await appendJpeg(form, 'frames', frames[i].uri, `frame_${String(i).padStart(2, '0')}.jpg`);
    payloadBytes = bytes === undefined || payloadBytes === undefined ? undefined : payloadBytes + bytes;
  }
  return { form, payloadBytes };
}

/** POST /v1/recognize/frames as multipart: one `meta` JSON part plus one `frames` part per JPEG. */
export async function recognizeFrames(
  client: ApiClient,
  meta: FramesMeta,
  frames: FrameUpload[],
  timeoutMs = 20000,
): Promise<{ result: RecognitionResult; payloadBytes?: number }> {
  const { form, payloadBytes } = await framesForm(meta, frames);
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

/** POST /v1/sessions: starts an always-on listening session (FR12). */
export async function createStreamSession(
  client: ApiClient,
  body: StreamSessionRequest,
  timeoutMs = 20000,
): Promise<StreamSession> {
  const { data, error, response } = await withTimeout(timeoutMs, (signal) =>
    client.POST('/v1/sessions', { body, signal }),
  );
  if (!data) throw new ApiError(describeError(error, response.status), response.status);
  return data;
}

/** POST /v1/sessions/{id}/frames as multipart, like recognizeFrames. A 404 means the session expired. */
export async function postStreamChunk(
  client: ApiClient,
  sessionId: string,
  meta: StreamChunkMeta,
  frames: FrameUpload[],
  timeoutMs = 20000,
): Promise<{ result: StreamChunkResult; payloadBytes?: number }> {
  const { form, payloadBytes } = await framesForm(meta, frames);
  const { data, error, response } = await withTimeout(timeoutMs, (signal) =>
    client.POST('/v1/sessions/{session_id}/frames', {
      params: { path: { session_id: sessionId } },
      body: { meta, frames: frames.map((f) => f.uri) },
      bodySerializer: () => form,
      signal,
    }),
  );
  if (!data) throw new ApiError(describeError(error, response.status), response.status);
  return { result: data, payloadBytes };
}

/** POST /v1/sessions/{id}/recognize as multipart: the last frames of a window session; ends the session. */
export async function finishWindowSession(
  client: ApiClient,
  sessionId: string,
  meta: WindowFinishMeta,
  frames: FrameUpload[],
  timeoutMs = 20000,
): Promise<{ result: RecognitionResult; payloadBytes?: number }> {
  const { form, payloadBytes } = await framesForm(meta, frames);
  const { data, error, response } = await withTimeout(timeoutMs, (signal) =>
    client.POST('/v1/sessions/{session_id}/recognize', {
      params: { path: { session_id: sessionId } },
      body: { meta, frames: frames.map((f) => f.uri) },
      bodySerializer: () => form,
      signal,
    }),
  );
  if (!data) throw new ApiError(describeError(error, response.status), response.status);
  return { result: data, payloadBytes };
}

/** POST /v1/recognize/landmarks: classify landmarks computed on the device. */
export async function recognizeLandmarks(
  client: ApiClient,
  body: LandmarksRequest,
  timeoutMs = 20000,
): Promise<{ result: RecognitionResult; payloadBytes: number }> {
  const { data, error, response } = await withTimeout(timeoutMs, (signal) =>
    client.POST('/v1/recognize/landmarks', { body, signal }),
  );
  if (!data) throw new ApiError(describeError(error, response.status), response.status);
  return { result: data, payloadBytes: JSON.stringify(body).length };
}

/** POST /v1/sessions/{id}/landmarks: the next chunk as device landmarks. A 404 means the session expired. */
export async function postStreamLandmarks(
  client: ApiClient,
  sessionId: string,
  body: StreamLandmarksChunk,
  timeoutMs = 20000,
): Promise<{ result: StreamChunkResult; payloadBytes: number }> {
  const { data, error, response } = await withTimeout(timeoutMs, (signal) =>
    client.POST('/v1/sessions/{session_id}/landmarks', {
      params: { path: { session_id: sessionId } },
      body,
      signal,
    }),
  );
  if (!data) throw new ApiError(describeError(error, response.status), response.status);
  return { result: data, payloadBytes: JSON.stringify(body).length };
}

/** POST /v1/debug/compare: the window's JPEGs plus the device's landmarks, one per JPEG. */
export async function debugCompare(
  client: ApiClient,
  meta: DebugCompareMeta,
  frames: FrameUpload[],
  timeoutMs = 30000,
): Promise<DebugCompareResult> {
  const { form } = await framesForm(meta, frames);
  const { data, error, response } = await withTimeout(timeoutMs, (signal) =>
    client.POST('/v1/debug/compare', {
      body: { meta, frames: frames.map((f) => f.uri) },
      bodySerializer: () => form,
      signal,
    }),
  );
  if (!data) throw new ApiError(describeError(error, response.status), response.status);
  return data;
}

/** DELETE /v1/sessions/{id}: stops listening; `segments` holds a sign still in progress, if any. */
export async function endStreamSession(client: ApiClient, sessionId: string, timeoutMs = 10000): Promise<StreamChunkResult> {
  const { data, error, response } = await withTimeout(timeoutMs, (signal) =>
    client.DELETE('/v1/sessions/{session_id}', { params: { path: { session_id: sessionId } }, signal }),
  );
  if (!data) throw new ApiError(describeError(error, response.status), response.status);
  return data;
}

export async function reportLatency(client: ApiClient, report: LatencyReport): Promise<void> {
  const { error, response } = await withTimeout(5000, (signal) =>
    client.POST('/v1/telemetry/latency', { body: report, signal }),
  );
  if (!response.ok) throw new ApiError(describeError(error, response.status), response.status);
}
