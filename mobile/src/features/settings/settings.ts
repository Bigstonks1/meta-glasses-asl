import AsyncStorage from '@react-native-async-storage/async-storage';
import { Platform } from 'react-native';

import type { LatencyReport } from '../../api/client';
import type { MockSet } from '../../sources/mock';
import type { FrameSourceKind } from '../../sources/types';

export type Settings = {
  serverUrl: string;
  apiKey: string;
  source: FrameSourceKind;
  /** Which bundled clip the mock source replays. */
  mockSet: MockSet;
  /** How the phone reaches the server; labels latency telemetry (set on the Trials screen). */
  network: NonNullable<LatencyReport['network']>;
};

// Default points at the Prism mock (`npm run mock:api`, port 4010). The Android
// emulator reaches the host machine at 10.0.2.2. On a real phone, set the laptop's
// LAN IP in Settings.
export const DEFAULT_SETTINGS: Settings = {
  serverUrl: Platform.OS === 'android' ? 'http://10.0.2.2:4010' : 'http://localhost:4010',
  apiKey: '',
  source: 'mock',
  mockSet: 'hands',
  network: 'unknown',
};

const KEY = 'glasssign.settings.v1';

export async function loadSettings(): Promise<Settings> {
  try {
    const raw = await AsyncStorage.getItem(KEY);
    return raw ? { ...DEFAULT_SETTINGS, ...(JSON.parse(raw) as Partial<Settings>) } : DEFAULT_SETTINGS;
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
