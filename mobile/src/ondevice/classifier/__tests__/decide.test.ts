import type { LandmarkFrame } from '../../../api/client';
import { decide, FALLBACK_PHRASE, handsRatio } from '../decide';
import type { PhoneSpec } from '../phoneSpec';
import { withThreshold } from '../phoneClassifier';

const spec: PhoneSpec = {
  modelId: 'test',
  input: 'pose',
  numFrames: 4,
  keypointIndices: [0],
  aspectRef: 4 / 3,
  confidenceThreshold: 0.9,
  labels: [
    { gloss: 'HELLO', english: 'hello' },
    { gloss: 'THANKYOU', english: 'thank you' },
    { gloss: 'YES', english: 'yes' },
  ],
};

it('speaks the top sign when its probability reaches tau', () => {
  const d = decide([0, 5, 1], spec, 2);

  expect(d.status).toBe('recognized');
  expect(d.speak_text).toBe('thank you');
  expect(d.predictions.map((p) => p.gloss)).toEqual(['THANKYOU', 'YES']);
  expect(d.predictions[0].score).toBeCloseTo(Math.exp(5) / (1 + Math.exp(5) + Math.exp(1)));
});

it('speaks the fallback phrase below tau but still lists the predictions', () => {
  const d = decide([1, 1.2, 0.8], spec, 3);

  expect(d).toMatchObject({ status: 'low_confidence', speak_text: FALLBACK_PHRASE });
  expect(d.predictions).toHaveLength(3);
});

it('refuses logits that do not match the labels', () => {
  expect(() => decide([1, 2], spec, 1)).toThrow('2 scores for 3 labels');
});

it('counts the frames with at least one hand', () => {
  const hand = [[0.5, 0.5, 0]];
  const frame = (left: number[][] | null, right: number[][] | null): LandmarkFrame => ({ t_ms: 0, pose: [], left_hand: left, right_hand: right, face: null });

  expect(handsRatio([frame(hand, null), frame(null, hand), frame(null, null), frame(null, null)])).toBe(0.5);
  expect(handsRatio([])).toBe(0);
});

it('decides at the threshold picked in Settings instead of the model τ', () => {
  const classifier = { spec, logits: async () => [] };
  const strict = withThreshold(classifier, 0.99).spec;

  expect(withThreshold(classifier, null).spec.confidenceThreshold).toBe(spec.confidenceThreshold);
  expect(decide([5, 0, 0], strict, 3).status).toBe('low_confidence');
  expect(decide([5, 0, 0], spec, 3).status).toBe('recognized');
});
