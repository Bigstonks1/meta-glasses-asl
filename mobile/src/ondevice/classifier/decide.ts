import type { LandmarkFrame, Prediction, RecognitionResult } from '../../api/client';
import type { PhoneSpec } from './phoneSpec';

/** The server's phrase for low confidence and no hands (asl_server.inference.FALLBACK_PHRASE). */
export const FALLBACK_PHRASE = "Sorry, I didn't catch that.";
/** Below this share of frames with a hand, the window is not classified (asl_server.inference). */
export const MIN_HANDS_RATIO = 0.2;

export type Decision = Pick<RecognitionResult, 'status' | 'predictions' | 'speak_text'>;

/** Share of the frames with at least one hand. */
export function handsRatio(frames: LandmarkFrame[]): number {
  if (frames.length === 0) return 0;
  return frames.filter((f) => f.left_hand !== null || f.right_hand !== null).length / frames.length;
}

export const NO_HANDS: Decision = { status: 'no_hands', predictions: [], speak_text: FALLBACK_PHRASE };

/** Softmax over the logits, the top `topK` signs, and the server's rule: speak the sign only at or above τ. */
export function decide(logits: readonly number[], spec: PhoneSpec, topK: number): Decision {
  if (logits.length !== spec.labels.length) {
    throw new Error(`The model gave ${logits.length} scores for ${spec.labels.length} labels`);
  }
  const max = Math.max(...logits);
  const exps = logits.map((z) => Math.exp(z - max));
  const total = exps.reduce((a, b) => a + b, 0);
  const predictions: Prediction[] = exps
    .map((e, i) => ({ gloss_id: i, gloss: spec.labels[i].gloss, english: spec.labels[i].english, score: e / total }))
    .sort((a, b) => b.score - a.score)
    .slice(0, topK);
  return predictions[0].score >= spec.confidenceThreshold
    ? { status: 'recognized', predictions, speak_text: predictions[0].english }
    : { status: 'low_confidence', predictions, speak_text: FALLBACK_PHRASE };
}
