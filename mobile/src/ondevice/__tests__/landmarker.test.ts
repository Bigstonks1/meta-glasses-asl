import { parseDetection } from '../landmarker';

const flat = (n: number, dims: number, v = 0.5) => Array.from({ length: n * dims }, () => v);

test('a native result becomes a contract LandmarkFrame', () => {
  const raw = { width: 360, height: 640, pose: flat(33, 4), rightHand: flat(21, 3), leftHand: null, face: flat(468, 3), ms: 12 };

  const d = parseDetection(raw, 66);

  expect(d.size).toEqual([360, 640]);
  expect(d.ms).toBe(12);
  expect(d.frame?.t_ms).toBe(66);
  expect(d.frame?.pose).toHaveLength(33);
  expect(d.frame?.pose[0]).toEqual([0.5, 0.5, 0.5, 0.5]);
  expect(d.frame?.right_hand).toHaveLength(21);
  expect(d.frame?.left_hand).toBeNull();
  expect(d.frame?.face).toHaveLength(468);
});

test('no pose means no frame to send', () => {
  expect(parseDetection({ width: 360, height: 640, pose: null, rightHand: flat(21, 3) }, 0).frame).toBeNull();
});

test('a part with the wrong point count or a non-number is treated as missing', () => {
  const raw = { width: 360, height: 640, pose: flat(33, 4), rightHand: flat(20, 3), face: [...flat(467, 3), NaN, 0, 0] };

  const d = parseDetection(raw, 0);

  expect(d.frame?.right_hand).toBeNull();
  expect(d.frame?.face).toBeNull();
});

test('a result without an image size is rejected', () => {
  expect(() => parseDetection({ pose: flat(33, 4) }, 0)).toThrow('no image size');
});

test('a pose given as one array per point (the iOS module) is read like a flat one', () => {
  const nested = Array.from({ length: 33 }, (_, i) => [i / 100, 0.5, -0.7, 0.99]);

  const d = parseDetection({ width: 360, height: 640, pose: nested }, 42);

  expect(d.frame?.pose).toEqual(nested);
});
