import { useCallback, useRef, useState } from 'react';
import { AccessibilityInfo } from 'react-native';

import type { ApiClient, LatencyReport, RecognitionResult } from '../../api/client';
import type { FrameSource } from '../../sources/types';
import { speak } from '../tts/speak';
import { runRecognition } from './runRecognition';

export type Phase = 'idle' | 'capturing' | 'sending' | 'done' | 'error';

export type RecognizeState = {
  phase: Phase;
  result?: RecognitionResult;
  error?: string;
  /** Client timestamps for `result`, once speech has started (debug line). */
  latency?: LatencyReport;
  fps?: number;
  /** Epoch ms when the current window opened (for the countdown). */
  startedAt?: number;
};

/** Push-to-recognize: toggle() opens the window, a second toggle() closes it early. */
export function useRecognize(client: ApiClient, getSource: () => FrameSource, sessionId: string) {
  const [state, setState] = useState<RecognizeState>({ phase: 'idle' });
  const stopRef = useRef<(() => void) | null>(null);

  const toggle = useCallback(() => {
    if (stopRef.current) {
      stopRef.current();
      stopRef.current = null;
      return;
    }
    if (state.phase === 'sending' || state.phase === 'capturing') return;

    const stopRequested = new Promise<void>((resolve) => {
      stopRef.current = resolve;
    });
    setState({ phase: 'capturing', startedAt: Date.now() });
    AccessibilityInfo.announceForAccessibility('Recognizing. The camera is on.');

    runRecognition(
      {
        client,
        source: getSource(),
        sessionId,
        speak: (text) => speak(text),
        onSending: () => {
          stopRef.current = null;
          setState({ phase: 'sending' });
        },
        onResult: (result) => setState({ phase: 'done', result }),
      },
      stopRequested,
    )
      .then(({ result, latency, fps }) =>
        setState((s) => (s.result?.request_id === result.request_id ? { ...s, latency, fps } : s)),
      )
      .catch((e: unknown) => {
        stopRef.current = null;
        setState({ phase: 'error', error: e instanceof Error ? e.message : String(e) });
      });
  }, [client, getSource, sessionId, state.phase]);

  return { state, toggle };
}
