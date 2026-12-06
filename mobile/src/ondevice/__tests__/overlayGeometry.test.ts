import { overlayGeometry } from '../overlayGeometry';

const pose = Array.from({ length: 33 }, () => [0.5, 0.5, 0, 1]);

test('a portrait image is letterboxed in a 3:4 box, centred', () => {
  const frame = { t_ms: 0, pose, left_hand: null, right_hand: [[0, 0, 0], ...Array.from({ length: 20 }, () => [1, 1, 0])] };

  const g = overlayGeometry(frame, [360, 640], [300, 400]);

  // 360x640 fits 400 px high: scale 0.625, 225 px wide, 37.5 px margin each side.
  const hand = g.dots.filter((d) => d.part === 'right_hand');
  expect(hand[0]).toEqual({ x: 37.5, y: 0, part: 'right_hand' });
  expect(hand[1]).toEqual({ x: 262.5, y: 400, part: 'right_hand' });
  expect(g.dots.filter((d) => d.part === 'pose')[0]).toEqual({ x: 150, y: 200, part: 'pose' });
});

test('a missing hand draws nothing', () => {
  const g = overlayGeometry({ t_ms: 0, pose, left_hand: null, right_hand: null }, [360, 640], [300, 400]);

  expect(g.dots.every((d) => d.part === 'pose')).toBe(true);
  expect(g.bones).toHaveLength(8);
});
