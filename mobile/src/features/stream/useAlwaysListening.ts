import { useCallback, useEffect, useRef, useState } from 'react';
import { AccessibilityInfo, AppState } from 'react-native';

import {
  type ApiClient,
  type LatencyReport,
  createStreamSession,
  endStreamSession,
  reportLatency,
} from '../../api/client';
import { httpChannel, type OpenChannel, type SessionChannel } from '../../api/sessionChannel';
import { type ClassifierVariant, loadPhoneClassifier, withThreshold } from '../../ondevice/classifier/phoneClassifier';
import { phoneStreamApi } from '../../ondevice/classifier/phoneStream';
import { deviceSource } from '../../ondevice/deviceRecognition';
import type { LandmarkedFrame } from '../../ondevice/landmarkingSource';
import type { Frame, FrameSource } from '../../sources/types';
import { jpegUploader, landmarkUploader, type Uploader } from '../recognize/uploader';
import type { Inference } from '../settings/settings';
import { phoneLatencyLog } from '../telemetry/latencyLog';
import { createSpeechQueue } from '../tts/speak';
import {
  type StreamApi,
  type StreamDeps,
  type StreamHandle,
  type StreamState,
  startStreamSession,
} from './streamController';

export type { StreamState } from './streamController';

/** A listening session's routes: created over HTTP, then its chunks and end go through `open`'s channel. */
export function streamApi<F extends Frame>(client: ApiClient, open: OpenChannel, uploader: Uploader<F>): StreamApi<F> {
  let channel: SessionChannel | undefined;
  return {
    async createSession(body) {
      const session = await createStreamSession(client, body);
      try {
        channel = await open(session);
      } catch (e) {
        void endStreamSession(client, session.session_id).catch(() => {});
        throw e;
      }
      return session;
    },
    postChunk(_id, meta, frames) {
      if (!channel) return Promise.reject(new Error('No session open'));
      return uploader.chunk(channel, meta, frames);
    },
    endSession: (id) => (channel ? channel.end() : endStreamSession(client, id)),
    reportLatency: (report) => reportLatency(client, report),
  };
}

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
  channel?: OpenChannel,
  /** Recognize on the phone with this model (stage 2): nothing reaches the laptop; telemetry is saved on the phone. */
  phoneModel: ClassifierVariant | null = null,
  /** The phone model's threshold; null uses the model's τ. */
  phoneThreshold: number | null = null,
) {
  const [state, setState] = useState<StreamState>({ phase: 'off', signing: false, transcript: [] });
  const [queue] = useState(() => createSpeechQueue());
  const handle = useRef<StreamHandle | null>(null);

  const toggle = useCallback(() => {
    if (handle.current) {
      void handle.current.stop('user');
      return;
    }
    const apiFor = <F extends Frame>(uploader: Uploader<F>) => streamApi(client, channel ?? httpChannel(client), uploader);
    const common = { speak: (text: string) => queue.enqueue(text), sessionId, network, onChange: setState };
    AccessibilityInfo.announceForAccessibility('Always listening is on. The camera stays on.');
    const start = async (): Promise<StreamHandle> => {
      if (inference === 'server') return startStreamSession({ ...common, api: apiFor(jpegUploader), source: getSource() });
      const api = phoneModel
        ? phoneStreamApi(withThreshold(await loadPhoneClassifier(phoneModel), phoneThreshold), phoneLatencyLog)
        : apiFor(landmarkUploader);
      const deps: StreamDeps<LandmarkedFrame> = { ...common, api, source: await deviceSource(getSource()) };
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
  }, [client, getSource, sessionId, network, queue, inference, channel, phoneModel, phoneThreshold]);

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
