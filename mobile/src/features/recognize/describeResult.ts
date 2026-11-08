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
      return 'Not confident enough to name a sign.';
    case 'no_hands':
      return 'No hands were visible in enough frames.';
  }
}

// Below this share of frames with a hand, a low-confidence result is most likely
// a framing problem rather than an unclear sign.
const PARTLY_IN_VIEW = 0.6;
// Below this, the camera probably saw nothing at all (covered lens, dark room).
const NOTHING_IN_VIEW = 0.1;

/**
 * What the wearer can do about an unsure result (FR4, US2), derived from status
 * and hands_detected_ratio only. Null for recognized results.
 */
export function resultHint(result: RecognitionResult): string | null {
  const ratio = result.hands_detected_ratio;
  switch (result.status) {
    case 'recognized':
      return null;
    case 'no_hands':
      return ratio === undefined || ratio < NOTHING_IN_VIEW
        ? 'Check that the lens is uncovered and the signer is well lit, then try again.'
        : 'Keep both hands in view of the camera, then try again.';
    case 'low_confidence':
      return ratio !== undefined && ratio < PARTLY_IN_VIEW
        ? 'Hands left the view for part of the sign. Keep both hands in view and try again.'
        : 'Ask the signer to sign again, a little slower.';
  }
}

/** What the signer reads on the "Show to signer" view (US6). */
export function signerText(result: RecognitionResult): { lead: string; main: string; foot: string } {
  return result.status === 'recognized'
    ? { lead: 'The app read your sign as', main: result.speak_text, foot: 'If that is wrong, please sign it again.' }
    : { lead: 'The app did not catch that sign.', main: 'Please sign again.', foot: signerHint(result) };
}

function signerHint(result: RecognitionResult): string {
  const ratio = result.hands_detected_ratio;
  if (result.status === 'no_hands' || (ratio !== undefined && ratio < PARTLY_IN_VIEW)) {
    return 'Keep both hands in view of the camera.';
  }
  return 'A little slower may help.';
}
