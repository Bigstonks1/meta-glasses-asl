import type { RecognitionResult } from '../../api/client';

export const STATUS_LABEL: Record<RecognitionResult['status'], string> = {
  recognized: 'Recognized',
  low_confidence: 'Low confidence',
  no_hands: 'No hands seen',
};

export function percent(score: number): string {
  return `${Math.round(score * 100)}%`;
}

/** One sentence that explains the status and the top-1 confidence (FR6). */
export function describeResult(result: RecognitionResult): string {
  const top = result.predictions[0];
  switch (result.status) {
    case 'recognized':
      return top ? `Best guess, ${percent(top.score)} confident` : 'Recognized';
    case 'low_confidence':
      return top
        ? `Not confident enough to name a sign. Top guess was ${percent(top.score)}.`
        : 'Not confident enough to name a sign.';
    case 'no_hands':
      return 'No hands were visible in enough frames.';
  }
}
