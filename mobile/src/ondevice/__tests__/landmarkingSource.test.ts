import type { Frame, FrameSource } from '../../sources/types';
import type { Detection, Landmarker } from '../landmarker';
import { type LandmarkedFrame, withLandmarks } from '../landmarkingSource';

const POSE = Array.from({ length: 33 }, () => [0.5, 0.5, 0, 1]);

function fakeLandmarker(opts: { failAt?: number; delayMs?: (i: number) => number } = {}) {
  const calls: number[] = [];
  let resets = 0;
  const landmarker: Landmarker = {
    reset: async () => {
      resets++;
    },
    detect: async (_uri, t_ms): Promise<Detection> => {
      const i = calls.length;
      calls.push(t_ms);
      await new Promise((r) => setTimeout(r, opts.delayMs?.(i) ?? 0));
      if (i === opts.failAt) throw new Error('landmarker crashed');
      const frame = t_ms % 2 === 0 ? { t_ms, pose: POSE, left_hand: null, right_hand: null } : null;
      return { frame, size: [360, 640], ms: 5 };
    },
  };
  return { landmarker, calls, resets: () => resets };
}

function pushSource() {
  let emit: (f: Frame) => void = () => {};
  const released: Frame[] = [];
  const source: FrameSource = {
    kind: 'mock',
    start: async () => {},
    stop: async () => ({ frames: [0, 1, 2].map((t) => ({ uri: `f${t}`, t_ms: t })), fps: 15 }),
    startStream: async (onFrame) => {
      emit = onFrame;
      return { fps: 15 };
    },
    stopStream: async () => {},
    releaseFrames: (frames) => released.push(...frames),
  };
  return { source, emit: (t: number) => emit({ uri: `f${t}`, t_ms: t }), released };
}

test('frames reach the caller in capture order with their landmarks, all before stopStream resolves', async () => {
  const { landmarker, resets } = fakeLandmarker({ delayMs: (i) => (i === 0 ? 30 : 0) });
  const { source, emit } = pushSource();
  const got: LandmarkedFrame[] = [];
  const s = withLandmarks(source, landmarker);

  await s.startStream((f) => got.push(f), () => {});
  [0, 1, 2].forEach(emit);
  await s.stopStream();

  expect(got.map((f) => [f.t_ms, f.landmarks === null])).toEqual([
    [0, false],
    [1, true],
    [2, false],
  ]);
  expect(got[0].size).toEqual([360, 640]);
  expect(resets()).toBe(1);
});

test('frames that arrive while the detector is behind are dropped and released, so stopping stays quick', async () => {
  const { landmarker } = fakeLandmarker({ delayMs: (i) => (i === 0 ? 30 : 0) });
  const { source, emit, released } = pushSource();
  const got: number[] = [];
  const s = withLandmarks(source, landmarker);

  await s.startStream((f) => got.push(f.t_ms), () => {});
  [0, 1, 2, 3, 4].forEach(emit);
  await s.stopStream();

  expect(got).toEqual([0, 1, 2]);
  expect(released.map((f) => f.t_ms)).toEqual([3, 4]);
});

test('a detection failure stops the stream once and releases the frames it drops', async () => {
  const { landmarker } = fakeLandmarker({ failAt: 1 });
  const { source, emit, released } = pushSource();
  const got: number[] = [];
  const errors: string[] = [];
  const s = withLandmarks(source, landmarker);

  await s.startStream((f) => got.push(f.t_ms), (e) => errors.push(e.message));
  [0, 1, 2].forEach(emit);
  await s.stopStream();

  expect(got).toEqual([0]);
  expect(errors).toEqual(['landmarker crashed']);
  expect(released.map((f) => f.t_ms)).toEqual([1, 2]);
});

test('a capture without streaming is detected when it stops', async () => {
  const { landmarker } = fakeLandmarker();
  const { source } = pushSource();
  const s = withLandmarks(source, landmarker);

  await s.start();
  const capture = await s.stop();

  expect(capture.frames.map((f) => f.landmarks?.t_ms ?? null)).toEqual([0, null, 2]);
});
