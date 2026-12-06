import type { LandmarkFrame } from '../api/client';
import fixture from '../ondevice/classifier/__tests__/segment.fixture.json';

/** A frame as scripts/make_segmenter_fixtures.py stores it: shoulders and hand x, y only. */
type Compact = { t_ms: number; shoulders: number[][]; left_hand: number[][] | null; right_hand: number[][] | null };

export type SegmentCase = {
  name: string;
  frames: LandmarkFrame[];
  size: [number, number] | null;
  states: string[];
  spans: { start: number; end: number; start_ms: number; end_ms: number }[];
};

/** The compact frame as a LandmarkFrame, as the script's expand(). */
function expand(f: Compact): LandmarkFrame {
  const pose = Array.from({ length: 33 }, () => [0, 0, 0, 0]);
  pose[11] = [f.shoulders[0][0], f.shoulders[0][1], 0, 0];
  pose[12] = [f.shoulders[1][0], f.shoulders[1][1], 0, 0];
  const hand = (h: number[][] | null) => (h ? h.map(([x, y]) => [x, y, 0]) : null);
  return { t_ms: f.t_ms, pose, left_hand: hand(f.left_hand), right_hand: hand(f.right_hand) };
}

export const SEGMENT_CONFIG = fixture.config;
export const ASPECT_REF = 4 / 3;

export const SEGMENT_CASES: SegmentCase[] = Object.entries(fixture.cases).map(([name, c]) => ({
  name,
  frames: (c.frames as Compact[]).map(expand),
  size: c.size as [number, number] | null,
  states: c.states,
  spans: c.spans,
}));
