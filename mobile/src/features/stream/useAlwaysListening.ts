import { useCallback, useEffect, useRef, useState } from 'react';
import { AccessibilityInfo, AppState } from 'react-native';

import {
  type ApiClient,
  type LatencyReport,
  createStreamSession,
  endStreamSession,
  reportLatency,
} from '../../api/client';
import { deviceSource } from '../../ondevice/deviceRecognition';
import type { LandmarkedFrame } from '../../ondevice/landmarkingSource';
import type { Frame, FrameSource } from '../../sources/types';
import { jpegUploader, landmarkUploader, type Uploader } from '../recognize/uploader';
import type { Inference } from '../settings/settings';
import { createSpeechQueue } from '../tts/speak';
import {
  type StreamApi,
  type StreamDeps,
  type StreamHandle,
  type StreamState,
  startStreamSession,
} from './streamController';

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
  inference: Inference = 'server',
) {
  const [state, setState] = useState<StreamState>({ phase: 'off', signing: false, transcript: [] });
  const [queue] = useState(() => createSpeechQueue());
  const handle = useRef<StreamHandle | null>(null);

  const toggle = useCallback(() => {
    if (handle.current) {
      void handle.current.stop('user');
      return;
    }
    const apiFor = <F extends Frame>(uploader: Uploader<F>): StreamApi<F> => ({
      createSession: (body) => createStreamSession(client, body),
      postChunk: (id, meta, frames) => uploader.chunk(client, id, meta, frames),
      endSession: (id) => endStreamSession(client, id),
      reportLatency: (report) => reportLatency(client, report),
    });
    const common = { speak: (text: string) => queue.enqueue(text), sessionId, network, onChange: setState };
    AccessibilityInfo.announceForAccessibility('Always listening is on. The camera stays on.');
    const start = async (): Promise<StreamHandle> => {
      if (inference === 'server') return startStreamSession({ ...common, api: apiFor(jpegUploader), source: getSource() });
      const deps: StreamDeps<LandmarkedFrame> = {
        ...common,
        api: apiFor(landmarkUploader),
        source: await deviceSource(getSource()),
      };
      return startStreamSession(deps);
    };
    const pending = start();
    const h: StreamHandle = {
      stop: (reason, error) => pending.then((s) => s.stop(reason, error), () => {}),
      done: pending.then((s) => s.done, () => {}),
    };
    pending.catch((e: unknown) =>
      setState({ phase: 'off', signing: false, transcript: [], stopReason: 'error', error: e instanceof Error ? e.message : String(e) }),
    );
    handle.current = h;
    void h.done.then(() => {
      if (handle.current === h) handle.current = null;
      AccessibilityInfo.announceForAccessibility('Always listening is off.');
    });
  }, [client, getSource, sessionId, network, queue, inference]);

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
