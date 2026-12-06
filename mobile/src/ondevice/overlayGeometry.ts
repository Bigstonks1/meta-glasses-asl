import type { LandmarkFrame } from '../api/client';

export type Part = 'pose' | 'left_hand' | 'right_hand';
export type Dot = { x: number; y: number; part: Part };
export type Bone = { x1: number; y1: number; x2: number; y2: number; part: Part };

const HAND: [number, number][] = [
  [0, 1], [1, 2], [2, 3], [3, 4], [0, 5], [5, 6], [6, 7], [7, 8], [5, 9], [9, 10], [10, 11],
  [11, 12], [9, 13], [13, 14], [14, 15], [15, 16], [13, 17], [0, 17], [17, 18], [18, 19], [19, 20],
];
/** Shoulders, arms and torso (MediaPipe pose indices). */
const UPPER_BODY: [number, number][] = [
  [11, 12], [11, 13], [13, 15], [12, 14], [14, 16], [11, 23], [12, 24], [23, 24],
];
const UPPER_BODY_POINTS = [...new Set(UPPER_BODY.flat())];

/**
 * Where to draw one frame's landmarks in a box of `box` px that shows the
 * `image` scaled to fit (letterboxed, like the previews' contain mode).
 */
export function overlayGeometry(
  frame: LandmarkFrame,
  image: [number, number],
  box: [number, number],
): { dots: Dot[]; bones: Bone[] } {
  const scale = Math.min(box[0] / image[0], box[1] / image[1]);
  const dx = (box[0] - image[0] * scale) / 2;
  const dy = (box[1] - image[1] * scale) / 2;
  const at = (p: number[]) => ({ x: dx + p[0] * image[0] * scale, y: dy + p[1] * image[1] * scale });

  const dots: Dot[] = [];
  const bones: Bone[] = [];
  const add = (points: number[][], part: Part, links: [number, number][], shown: number[]) => {
    for (const i of shown) dots.push({ ...at(points[i]), part });
    for (const [a, b] of links) {
      const p = at(points[a]);
      const q = at(points[b]);
      bones.push({ x1: p.x, y1: p.y, x2: q.x, y2: q.y, part });
    }
  };
  add(frame.pose, 'pose', UPPER_BODY, UPPER_BODY_POINTS);
  if (frame.left_hand) add(frame.left_hand, 'left_hand', HAND, HAND.map((_, i) => i));
  if (frame.right_hand) add(frame.right_hand, 'right_hand', HAND, HAND.map((_, i) => i));
  return { dots, bones };
}
