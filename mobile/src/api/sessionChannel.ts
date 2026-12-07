import {
  type ApiClient,
  ApiError,
  endStreamSession,
  finishWindowSession,
  type FrameUpload,
  postStreamChunk,
  postStreamLandmarks,
  type RecognitionResult,
  type StreamChunkMeta,
  type StreamChunkResult,
  type StreamLandmarksChunk,
  type StreamSession,
  type WindowFinishMeta,
} from './client';
import { readJpeg as readJpegFile } from './readJpeg';
import type { components } from './schema';

type WsFramesHeader = components['schemas']['WsFramesHeader'];
type WsFinish = components['schemas']['WsFinish'];
type WsLandmarks = components['schemas']['WsLandmarks'];
type WsServerMessage = components['schemas']['WsServerMessage'];
type ErrorCode = components['schemas']['Error']['code'];

type Sent<R> = { result: R; payloadBytes?: number };

/**
 * One session's traffic after it is created: HTTP routes or a WebSocket
 * (contract x-websocket). The recognize flows use only this, so the transport
 * is a setting (Settings.transport).
 */
export type SessionChannel = {
  /** Sends a chunk of frames while the window or stream is open. */
  chunk(meta: StreamChunkMeta, frames: FrameUpload[]): Promise<Sent<StreamChunkResult>>;
  /** Sends a chunk of landmarks computed on the phone (FR13). */
  landmarks(chunk: StreamLandmarksChunk): Promise<Sent<StreamChunkResult>>;
  /** Sends a window's last frames (none for landmarks) and recognizes the window; ends the session. */
  finishWindow(meta: WindowFinishMeta, frames: FrameUpload[]): Promise<Sent<RecognitionResult>>;
  /** Stops a stream session; `segments` holds a sign still in progress. */
  end(): Promise<StreamChunkResult>;
  /** Abandons the session without a result. Never throws. */
  cancel(): void;
};

export type OpenChannel = (session: StreamSession) => Promise<SessionChannel>;

/** The session routes over HTTP (contract 1.3): one request per chunk. */
export function httpChannel(client: ApiClient, timeoutMs?: number): OpenChannel {
  return async ({ session_id: id }) => ({
    chunk: (meta, frames) => postStreamChunk(client, id, meta, frames, timeoutMs),
    landmarks: (chunk) => postStreamLandmarks(client, id, chunk, timeoutMs),
    finishWindow: (meta, frames) => finishWindowSession(client, id, meta, frames, timeoutMs),
    end: () => endStreamSession(client, id),
    cancel: () => void endStreamSession(client, id).catch(() => {}),
  });
}

/** The parts of a WebSocket the channel uses; React Native's WebSocket takes headers as a third argument. */
export type SocketLike = {
  onopen: (() => void) | null;
  onmessage: ((e: { data: unknown }) => void) | null;
  onclose: ((e: { code: number; reason: string }) => void) | null;
  onerror: (() => void) | null;
  send(data: string | ArrayBuffer): void;
  close(code?: number): void;
};
export type SocketCtor = new (url: string, protocols?: string | string[], options?: { headers?: Record<string, string> }) => SocketLike;

/** The platform WebSocket behind SocketLike. React Native reads `options.headers`; browsers ignore it. */
class PlatformSocket implements SocketLike {
  onopen: SocketLike['onopen'] = null;
  onmessage: SocketLike['onmessage'] = null;
  onclose: SocketLike['onclose'] = null;
  onerror: SocketLike['onerror'] = null;
  private readonly ws: WebSocket;

  constructor(url: string, protocols?: string | string[], options?: { headers?: Record<string, string> }) {
    // The DOM type declares two arguments; Reflect.construct passes React Native's third.
    this.ws = Reflect.construct(WebSocket, [url, protocols, options]);
    this.ws.onopen = () => this.onopen?.();
    this.ws.onmessage = (e) => this.onmessage?.({ data: e.data });
    this.ws.onclose = (e) => this.onclose?.({ code: e.code, reason: e.reason });
    this.ws.onerror = () => this.onerror?.();
  }

  send(data: string | ArrayBuffer) {
    this.ws.send(data);
  }

  close(code?: number) {
    this.ws.close(code);
  }
}

const STATUS: Record<ErrorCode, number> = {
  bad_request: 400,
  unauthorized: 401,
  payload_too_large: 413,
  model_not_loaded: 503,
  not_implemented: 501,
  session_not_found: 404,
  internal: 500,
};

const SERVER_TYPES = new Set(['chunk_result', 'result', 'ended', 'error']);

function parse(data: unknown): WsServerMessage | null {
  if (typeof data !== 'string') return null;
  const msg: unknown = JSON.parse(data);
  return isServerMessage(msg) ? msg : null;
}

// The server is contract-tested against these schemas; the type tag is all the app checks.
function isServerMessage(msg: unknown): msg is WsServerMessage {
  return typeof msg === 'object' && msg !== null && 'type' in msg && typeof msg.type === 'string' && SERVER_TYPES.has(msg.type);
}

function strip<T extends { type: string }>(msg: T): Omit<T, 'type'> {
  const { type: _type, ...rest } = msg;
  return rest;
}

/**
 * Opens a WebSocket per session. Each request waits for its replies in order:
 * the server answers one message at a time. An `error` reply rejects the
 * request it answers with the HTTP status of the same error, so callers handle
 * a 404 (session gone) as they do for HTTP.
 */
export function socketChannel(config: {
  baseUrl: string;
  apiKey?: string;
  timeoutMs?: number;
  WebSocket?: SocketCtor;
  readJpeg?: (uri: string) => Promise<ArrayBuffer>;
}): OpenChannel {
  const Ctor = config.WebSocket ?? PlatformSocket;
  const read = config.readJpeg ?? readJpegFile;
  const timeoutMs = config.timeoutMs ?? 20000;
  const base = config.baseUrl.trim().replace(/\/+$/, '').replace(/^http/, 'ws');
  const apiKey = config.apiKey?.trim();

  return (session) =>
    new Promise((resolve, reject) => {
      const ws = new Ctor(`${base}/v1/sessions/${session.session_id}/ws`, undefined, apiKey ? { headers: { 'X-API-Key': apiKey } } : undefined);
      type Waiter = { resolve: (m: WsServerMessage) => void; reject: (e: Error) => void; timer: ReturnType<typeof setTimeout> };
      const waiters: Waiter[] = [];
      let opened = false;
      let lastSeq = -1;

      const failAll = (e: Error) => {
        for (const w of waiters.splice(0)) {
          clearTimeout(w.timer);
          w.reject(e);
        }
      };
      const reply = () =>
        new Promise<WsServerMessage>((res, rej) => {
          const timer = setTimeout(() => {
            ws.close(1000);
            failAll(new Error(`The server took more than ${Math.round(timeoutMs / 1000)} s to answer. Check that it is still running.`));
          }, timeoutMs);
          waiters.push({ resolve: res, reject: rej, timer });
        });
      const expect = async <T extends WsServerMessage['type']>(type: T): Promise<Extract<WsServerMessage, { type: T }>> => {
        const msg = await reply();
        if (msg.type === 'error') throw new ApiError(msg.message, STATUS[msg.code]);
        if (!isType(msg, type)) throw new Error(`Expected ${type} from the server, got ${msg.type}`);
        return msg;
      };
      const sendFrames = async (header: Omit<WsFramesHeader, 'type' | 'count'>, frames: FrameUpload[]) => {
        const bytes = await Promise.all(frames.map((f) => read(f.uri)));
        const full: WsFramesHeader = { type: 'frames', ...header, count: frames.length };
        ws.send(JSON.stringify(full));
        for (const b of bytes) ws.send(b);
        lastSeq = header.seq;
        return bytes.reduce((n, b) => n + b.byteLength, 0);
      };
      const finish = (extra: Omit<WsFinish, 'type' | 'seq'> = {}) => {
        const msg: WsFinish = { type: 'finish', seq: lastSeq + 1, ...extra };
        ws.send(JSON.stringify(msg));
      };

      ws.onopen = () => {
        opened = true;
        resolve({
          async chunk(meta, frames) {
            const payloadBytes = await sendFrames(meta, frames);
            return { result: strip(await expect('chunk_result')), payloadBytes };
          },
          async landmarks(chunk) {
            const msg: WsLandmarks = { type: 'landmarks', ...chunk };
            const text = JSON.stringify(msg);
            ws.send(text);
            lastSeq = chunk.seq;
            return { result: strip(await expect('chunk_result')), payloadBytes: text.length };
          },
          async finishWindow(meta, frames) {
            const { client_request_id, ...header } = meta;
            let payloadBytes = 0;
            const chunk = frames.length > 0 ? ((payloadBytes = await sendFrames(header, frames)), expect('chunk_result')) : null;
            finish(client_request_id ? { client_request_id } : {});
            const result = expect('result');
            await chunk;
            return { result: strip(await result), payloadBytes };
          },
          async end() {
            finish();
            return strip(await expect('ended'));
          },
          cancel() {
            ws.close(1000);
          },
        });
      };
      ws.onmessage = (e) => {
        const msg = parse(e.data);
        const w = waiters.shift();
        if (!w) return;
        clearTimeout(w.timer);
        if (msg) w.resolve(msg);
        else w.reject(new Error('The server sent a message the app does not understand.'));
      };
      ws.onclose = (e) => {
        const error = new ApiError(`The connection to the server closed (code ${e.code}).`, 0);
        if (!opened) reject(new Error('Could not open a WebSocket to the server. Check the address in Settings.'));
        failAll(error);
      };
      ws.onerror = () => {
        if (!opened) reject(new Error('Could not open a WebSocket to the server. Check the address in Settings.'));
      };
    });
}

function isType<T extends WsServerMessage['type']>(msg: WsServerMessage, type: T): msg is Extract<WsServerMessage, { type: T }> {
  return msg.type === type;
}
