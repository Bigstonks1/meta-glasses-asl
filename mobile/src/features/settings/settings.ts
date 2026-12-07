import AsyncStorage from '@react-native-async-storage/async-storage';
import { Platform } from 'react-native';

import type { LatencyReport } from '../../api/client';
import type { ClassifierVariant } from '../../ondevice/classifier/phoneClassifier';
import type { MockSet } from '../../sources/mock';
import type { FrameSourceKind, GlassesResolution } from '../../sources/types';

export type Settings = {
  serverUrl: string;
  apiKey: string;
  source: FrameSourceKind;
  /** Which bundled clip the mock source replays. */
  mockSet: MockSet;
  /** Glasses camera stream preset; low is the measured default (14 fps over Bluetooth). */
  glassesResolution: GlassesResolution;
  /** How the phone reaches the server; labels latency telemetry (set on the Trials screen). */
  network: NonNullable<LatencyReport['network']>;
  /** Longest capture window in ms (FR2 default 2.5 s; a tap ends it early). */
  windowMs: number;
  /**
   * Glasses test-set recording: ask the server to save each window's landmarks (never frames;
   * the server must also be started with ASL_LANDMARK_STORE). Off on every launch.
   */
  storeLandmarks: boolean;
  /** Where landmarks are computed (FR13). `device_landmarks`: on the phone; the laptop still classifies. */
  inference: Inference;
  /** Device inference only: draw the phone's landmarks over the preview. */
  landmarkOverlay: boolean;
  /** Device inference only: after each push window, send its frames and landmarks to /v1/debug/compare. */
  debugCompare: boolean;
  /** How session chunks reach the server: one HTTP request each, or one WebSocket per session. */
  transport: Transport;
  /** Device landmarks only: who recognizes a push window, the laptop or a model on the phone (stage 2). */
  classifier: Classifier;
  /** Phone models only: the score a sign needs to be spoken; null uses the model's own τ. */
  confidenceThreshold: number | null;
};

export type Classifier = 'laptop' | 'phone_fp32' | 'phone_int8' | 'phone_webcam' | 'phone_kaggle';

/** Threshold choices in Settings; null is the model's own τ (chosen on val). */
export const THRESHOLD_CHOICES = [null, 0.5, 0.7, 0.8, 0.9, 0.95] as const;

/**
 * The model the phone runs for push windows, or null when the laptop recognizes them. Test-set
 * recording (storeLandmarks) keeps the laptop, which saves the landmarks.
 */
export function phoneModel(s: Pick<Settings, 'inference' | 'classifier' | 'storeLandmarks'>): ClassifierVariant | null {
  if (s.inference !== 'device_landmarks' || s.storeLandmarks) return null;
  switch (s.classifier) {
    case 'laptop':
      return null;
    case 'phone_fp32':
      return 'fp32';
    case 'phone_int8':
      return 'int8';
    case 'phone_webcam':
      return 'webcam';
    case 'phone_kaggle':
      return 'kaggle';
  }
}

export type Transport = 'http' | 'websocket';

export type Inference = 'server' | 'device_landmarks';

/** Capture window choices in Settings. 2.5 s is the FR2 default; 5.5 s is for slower signers and the glasses spike. */
export const WINDOW_CHOICES_MS = [2500, 5500] as const;

// Default points at the Prism mock (`npm run mock:api`, port 4010). The Android
// emulator reaches the host machine at 10.0.2.2. On a real phone, set the laptop's
// LAN IP in Settings.
export const DEFAULT_SETTINGS: Settings = {
  serverUrl: Platform.OS === 'android' ? 'http://10.0.2.2:4010' : 'http://localhost:4010',
  apiKey: '',
  source: 'mock',
  mockSet: 'hands',
  glassesResolution: 'low',
  network: 'unknown',
  windowMs: WINDOW_CHOICES_MS[0],
  storeLandmarks: false,
  inference: 'server',
  landmarkOverlay: true,
  debugCompare: false,
  transport: 'http',
  classifier: 'laptop',
  confidenceThreshold: null,
};

const KEY = 'glasssign.settings.v1';

const SOURCES = ['glasses', 'phone_camera', 'mock'] as const satisfies readonly FrameSourceKind[];
const MOCK_SETS = ['hands', 'dark'] as const satisfies readonly MockSet[];
const RESOLUTIONS = ['low', 'medium', 'high'] as const satisfies readonly GlassesResolution[];
const INFERENCES = ['server', 'device_landmarks'] as const satisfies readonly Inference[];
const TRANSPORTS = ['http', 'websocket'] as const satisfies readonly Transport[];
const CLASSIFIERS = ['laptop', 'phone_fp32', 'phone_int8', 'phone_webcam', 'phone_kaggle'] as const satisfies readonly Classifier[];
const NETWORKS = ['wifi', 'hotspot', 'tunnel', 'unknown'] as const satisfies readonly Settings['network'][];

function oneOf<T>(choices: readonly T[], value: unknown, fallback: T): T {
  return choices.find((c) => c === value) ?? fallback;
}

/**
 * Stored settings, from any older app version or a damaged value, as valid Settings: each
 * field that is missing or not a valid value gets its default. Recording is never on at launch.
 */
export function parseSettings(saved: unknown): Settings {
  const s: Record<string, unknown> = typeof saved === 'object' && saved !== null ? { ...saved } : {};
  const d = DEFAULT_SETTINGS;
  return {
    serverUrl: typeof s.serverUrl === 'string' ? s.serverUrl : d.serverUrl,
    apiKey: typeof s.apiKey === 'string' ? s.apiKey : d.apiKey,
    source: oneOf(SOURCES, s.source, d.source),
    mockSet: oneOf(MOCK_SETS, s.mockSet, d.mockSet),
    glassesResolution: oneOf(RESOLUTIONS, s.glassesResolution, d.glassesResolution),
    network: oneOf(NETWORKS, s.network, d.network),
    windowMs: oneOf(WINDOW_CHOICES_MS, s.windowMs, d.windowMs),
    storeLandmarks: false,
    inference: oneOf(INFERENCES, s.inference, d.inference),
    landmarkOverlay: typeof s.landmarkOverlay === 'boolean' ? s.landmarkOverlay : d.landmarkOverlay,
    debugCompare: typeof s.debugCompare === 'boolean' ? s.debugCompare : d.debugCompare,
    transport: oneOf(TRANSPORTS, s.transport, d.transport),
    classifier: oneOf(CLASSIFIERS, s.classifier, d.classifier),
    confidenceThreshold: oneOf(THRESHOLD_CHOICES, s.confidenceThreshold, d.confidenceThreshold),
  };
}

export async function loadSettings(): Promise<Settings> {
  try {
    const raw = await AsyncStorage.getItem(KEY);
    return parseSettings(raw ? JSON.parse(raw) : {});
  } catch {
    return DEFAULT_SETTINGS;
  }
}

export async function saveSettings(settings: Settings): Promise<void> {
  await AsyncStorage.setItem(KEY, JSON.stringify(settings));
}

/** Trims, adds http:// when no scheme was typed (so "192.168.1.20:8001" works), drops trailing slashes. */
export function normalizeServerUrl(url: string): string {
  const trimmed = url.trim().replace(/\/+$/, '');
  return /^[a-z][a-z0-9+.-]*:\/\//i.test(trimmed) ? trimmed : `http://${trimmed}`;
}

/** Returns an error message, or null if the URL is usable (after normalizeServerUrl). */
export function validateServerUrl(url: string): string | null {
  const m = /^https?:\/\/[^\s/:?#]+(?::(\d+))?(?:\/[^\s]*)?$/i.exec(normalizeServerUrl(url));
  if (!m || (m[1] !== undefined && (Number(m[1]) < 1 || Number(m[1]) > 65535))) {
    return 'Enter a full address, like http://192.168.1.20:8001';
  }
  return null;
}
