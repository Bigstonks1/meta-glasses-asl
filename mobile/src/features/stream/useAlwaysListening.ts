import { useCallback, useEffect, useRef, useState } from 'react';
import { AccessibilityInfo, AppState } from 'react-native';

import {
  type ApiClient,
  type LatencyReport,
  createStreamSession,
  endStreamSession,
  postStreamChunk,
  reportLatency,
} from '../../api/client';
import type { FrameSource } from '../../sources/types';
import { createSpeechQueue } from '../tts/speak';
import { type StreamApi, type StreamHandle, type StreamState, startStreamSession } from './streamController';

export type { StreamState } from './streamController';

/**
 * Always-on listening (FR12) for the Recognize screen. Off on every launch:
 * the state lives only in memory. toggle() turns it on or off; leaving the
 * foreground or the screen turns it off and drops unsent frames.
 */
export function useAlwaysListening(
  client: ApiClient,
  getSource: () => FrameSource,
  sessionId: string,
  network?: LatencyReport['network'],
) {
  const [state, setState] = useState<StreamState>({ phase: 'off', signing: false, transcript: [] });
  const [queue] = useState(() => createSpeechQueue());
  const handle = useRef<StreamHandle | null>(null);

  const toggle = useCallback(() => {
    if (handle.current) {
      void handle.current.stop('user');
      return;
    }
    const api: StreamApi = {
      createSession: (body) => createStreamSession(client, body),
      postChunk: (id, meta, frames) => postStreamChunk(client, id, meta, frames),
      endSession: (id) => endStreamSession(client, id),
      reportLatency: (report) => reportLatency(client, report),
    };
    AccessibilityInfo.announceForAccessibility('Always listening is on. The camera stays on.');
    const h = startStreamSession({
      api,
      source: getSource(),
      speak: (text) => queue.enqueue(text),
      sessionId,
      network,
      onChange: setState,
    });
    handle.current = h;
    void h.done.then(() => {
      if (handle.current === h) handle.current = null;
      AccessibilityInfo.announceForAccessibility('Always listening is off.');
    });
  }, [client, getSource, sessionId, network, queue]);

  useEffect(() => {
    const sub = AppState.addEventListener('change', (next) => {
      if (next !== 'active') void handle.current?.stop('background');
    });
    return () => {
      sub.remove();
      void handle.current?.stop('background');
    };
  }, []);

  return { state, on: state.phase !== 'off', toggle };
}
