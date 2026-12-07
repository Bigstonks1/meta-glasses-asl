import { useCallback, useEffect, useState } from 'react';
import { AccessibilityInfo, AppState } from 'react-native';

import type { ApiClient, LatencyReport } from '../../api/client';
import type { OpenChannel } from '../../api/sessionChannel';
import { type ClassifierVariant, loadPhoneClassifier, withThreshold } from '../../ondevice/classifier/phoneClassifier';
import { onPhone } from '../../ondevice/classifier/phoneSession';
import { compareWithServer, deviceSource } from '../../ondevice/deviceRecognition';
import type { FrameSource } from '../../sources/types';
import type { Inference } from '../settings/settings';
import { phoneLatencyLog } from '../telemetry/latencyLog';
import { speak } from '../tts/speak';
import { type RecognizeState, type Settled, createRecognizer } from './recognizer';
import type { LandmarkedFrame } from '../../ondevice/landmarkingSource';
import {
  type RecognitionDeps,
  runRecognition,
  runRecognitionWith,
  type StopReason,
  TOP_K,
  type UploadDeps,
} from './runRecognition';
import { landmarkUploader } from './uploader';

export type { Phase, RecognizeState, Settled } from './recognizer';

type Options = {
  network?: LatencyReport['network'];
  /** Longest capture window in ms; runRecognition's default (FR2) when unset. */
  maxWindowMs?: number;
  /** Glasses test-set recording (Settings). */
  storeLandmarks?: boolean;
  /** Called once per finished attempt (not for cancelled windows). */
  onSettled?: (settled: Settled) => void;
  /** Where landmarks are computed (FR13); server when unset. */
  inference?: Inference;
  /** Device inference: send each window to /v1/debug/compare after the answer. */
  debugCompare?: boolean;
  /** HTTP or WebSocket for the window's chunks (Settings.transport). */
  channel?: OpenChannel;
  /** Device inference: the model the phone recognizes with (settings.phoneModel); the laptop when null. */
  phoneModel?: ClassifierVariant | null;
  /** The phone model's threshold (settings.confidenceThreshold); null uses the model's τ. */
  phoneThreshold?: number | null;
};

/** One push window: landmarks on the phone when `inference` says so, and the sign too with a `phoneModel`. */
async function recognize(
  deps: RecognitionDeps,
  stop: Promise<StopReason>,
  inference: Inference,
  compare: boolean,
  phoneModel: ClassifierVariant | null,
  phoneThreshold: number | null,
) {
  if (inference === 'server') return runRecognition(deps, stop);
  const source = await deviceSource(deps.source);
  const phone = phoneModel
    ? onPhone(withThreshold(await loadPhoneClassifier(phoneModel), phoneThreshold), TOP_K, phoneLatencyLog)
    : {};
  const device: UploadDeps<LandmarkedFrame> = { ...deps, source, uploader: landmarkUploader, ...phone };
  if (compare) device.afterAnswer = (frames) => compareWithServer(deps.client, frames, source.kind);
  return runRecognitionWith(device, stop);
}

/**
 * Push-to-recognize: toggle() opens the window, a second toggle() closes it
 * early. Taps while a request is in flight are ignored, and the window is
 * cancelled (nothing sent) if the app leaves the foreground.
 */
export function useRecognize(client: ApiClient, getSource: () => FrameSource, sessionId: string, opts: Options = {}) {
  const [state, setState] = useState<RecognizeState>({ phase: 'idle' });
  const [recognizer] = useState(() => createRecognizer(setState));
  const { network, maxWindowMs, storeLandmarks, onSettled, inference = 'server', debugCompare = false, channel } = opts;
  const phoneModel = opts.phoneModel ?? null;
  const phoneThreshold = opts.phoneThreshold ?? null;

  const toggle = useCallback(() => {
    recognizer.toggle((stopRequested, hooks) => {
      AccessibilityInfo.announceForAccessibility('Recognizing. The camera is on.');
      return recognize(
        {
          client,
          source: getSource(),
          sessionId,
          network,
          maxWindowMs,
          storeLandmarks,
          channel,
          speak: (text) => speak(text),
          ...hooks,
        },
        stopRequested,
        inference,
        debugCompare,
        phoneModel,
        phoneThreshold,
      );
    }, onSettled);
  }, [recognizer, client, getSource, sessionId, network, maxWindowMs, storeLandmarks, onSettled, inference, debugCompare, channel, phoneModel, phoneThreshold]);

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
