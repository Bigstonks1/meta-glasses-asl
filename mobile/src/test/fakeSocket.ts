import type { SocketLike } from '../api/sessionChannel';
import { RESULT } from './fakeServer';

type Message = Record<string, unknown>;

/**
 * Plays the server's side of a session WebSocket (contract x-websocket):
 * answers each frames or landmarks chunk with chunk_result, and finish with result (window)
 * or ended (stream). `mode` is the session's mode.
 */
export function fakeSocketServer(mode: 'window' | 'stream' = 'window') {
  const sockets: FakeServerSocket[] = [];

  class FakeServerSocket implements SocketLike {
    onopen: SocketLike['onopen'] = null;
    onmessage: SocketLike['onmessage'] = null;
    onclose: SocketLike['onclose'] = null;
    onerror: SocketLike['onerror'] = null;
    received: Message[] = [];
    binary = 0;
    closed = false;
    private awaiting = 0;

    constructor(readonly url: string) {
      sockets.push(this);
      setTimeout(() => this.onopen?.(), 0);
    }

    send(data: string | ArrayBuffer) {
      if (typeof data !== 'string') {
        this.binary++;
        if (--this.awaiting === 0) this.answer({ type: 'chunk_result', session_id: 'sess-1', request_id: 'ws-chunk', segments: [], signing: false });
        return;
      }
      const msg: Message = JSON.parse(data);
      this.received.push(msg);
      if (msg.type === 'frames') this.awaiting = Number(msg.count);
      if (msg.type === 'landmarks') this.answer({ type: 'chunk_result', session_id: 'sess-1', request_id: 'ws-chunk', segments: [], signing: false });
      if (msg.type === 'finish') {
        this.answer(
          mode === 'window'
            ? { type: 'result', ...RESULT, request_id: 'ws-result', client_request_id: msg.client_request_id }
            : { type: 'ended', session_id: 'sess-1', request_id: 'ws-ended', segments: [], signing: false },
        );
        this.close();
      }
    }

    close() {
      if (this.closed) return;
      this.closed = true;
      setTimeout(() => this.onclose?.({ code: 1000, reason: '' }), 0);
    }

    private answer(msg: Message) {
      setTimeout(() => this.onmessage?.({ data: JSON.stringify(msg) }), 0);
    }
  }

  return { WebSocket: FakeServerSocket, sockets };
}
