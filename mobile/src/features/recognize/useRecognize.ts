import { useCallback, useEffect, useState } from 'react';
import { AccessibilityInfo, AppState } from 'react-native';

import type { ApiClient, LatencyReport } from '../../api/client';
import type { FrameSource } from '../../sources/types';
import { speak } from '../tts/speak';
import { type RecognizeState, type Settled, createRecognizer } from './recognizer';
import { runRecognition } from './runRecognition';

export type { Phase, RecognizeState, Settled } from './recognizer';

type Options = {
  network?: LatencyReport['network'];
  /** Longest capture window in ms; runRecognition's default (FR2) when unset. */
  maxWindowMs?: number;
  /** Glasses test-set recording (Settings). */
  storeLandmarks?: boolean;
  /** Called once per finished attempt (not for cancelled windows). */
  onSettled?: (settled: Settled) => void;
};

/**
 * Push-to-recognize: toggle() opens the window, a second toggle() closes it
 * early. Taps while a request is in flight are ignored, and the window is
 * cancelled (nothing sent) if the app leaves the foreground.
 */
export function useRecognize(client: ApiClient, getSource: () => FrameSource, sessionId: string, opts: Options = {}) {
  const [state, setState] = useState<RecognizeState>({ phase: 'idle' });
  const [recognizer] = useState(() => createRecognizer(setState));
  const { network, maxWindowMs, storeLandmarks, onSettled } = opts;

  const toggle = useCallback(() => {
    recognizer.toggle((stopRequested, hooks) => {
      AccessibilityInfo.announceForAccessibility('Recognizing. The camera is on.');
      return runRecognition(
        {
          client,
          source: getSource(),
          sessionId,
          network,
          maxWindowMs,
          storeLandmarks,
          speak: (text) => speak(text),
          ...hooks,
        },
        stopRequested,
      );
    }, onSettled);
  }, [recognizer, client, getSource, sessionId, network, maxWindowMs, storeLandmarks, onSettled]);

  useEffect(() => {
    const sub = AppState.addEventListener('change', (next) => {
      if (next !== 'active') recognizer.cancel();
    });
    return () => {
      sub.remove();
      recognizer.cancel();
    };
  }, [recognizer]);

  return { state, toggle };
}
