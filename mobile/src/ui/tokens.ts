import { Platform } from 'react-native';

// Paper-and-ink palette with one saturated "live" color reserved for the
// recognizing state, so the camera-on moment cannot be mistaken for anything else.
export const color = {
  paper: '#FFFFFF',
  ink: '#000000',
  muted: '#575757', // 7:1 on paper
  rule: '#D6D6D6',
  live: '#3D1FD6', // recognizing state background; white text is 9:1
  onLive: '#FFFFFF',
  caution: '#FFE14D', // low_confidence / no_hands marker, used with ink text
  danger: '#B3261E',
  ok: '#14743A',
} as const;

// Large light serif for the word being spoken; plain grotesque for everything else.
export const font = {
  display: Platform.select({ ios: 'Georgia', android: 'serif', default: 'Georgia, "Times New Roman", serif' }),
  text: Platform.select({ ios: 'System', android: 'sans-serif', default: 'system-ui, -apple-system, "Segoe UI", Roboto, sans-serif' }),
} as const;

// Modular scale (~1.33), nothing under 15 so it stays readable at arm's length.
export const size = {
  small: 15,
  body: 17,
  lead: 20,
  title: 34,
  hero: 60,
} as const;

export const space = {
  xs: 4,
  s: 8,
  m: 16,
  l: 24,
  xl: 40,
  xxl: 64,
} as const;

export const touch = {
  min: 48, // minimum tap target
  primary: 76, // the Listen button
} as const;
