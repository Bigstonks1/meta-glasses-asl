import AsyncStorage from '@react-native-async-storage/async-storage';
import { Platform } from 'react-native';

import type { FrameSourceKind } from '../../sources/types';

export type Settings = {
  serverUrl: string;
  apiKey: string;
  source: FrameSourceKind;
};

// Default points at the Prism mock (`npm run mock:api`, port 4010). The Android
// emulator reaches the host machine at 10.0.2.2. On a real phone, set the laptop's
// LAN IP in Settings.
export const DEFAULT_SETTINGS: Settings = {
  serverUrl: Platform.OS === 'android' ? 'http://10.0.2.2:4010' : 'http://localhost:4010',
  apiKey: '',
  source: 'mock',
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

/** Returns an error message, or null if the URL is usable. */
export function validateServerUrl(url: string): string | null {
  const trimmed = url.trim();
  if (!/^https?:\/\/[^\s/]+/i.test(trimmed)) return 'Enter a full address, like http://192.168.1.20:8000';
  return null;
}
