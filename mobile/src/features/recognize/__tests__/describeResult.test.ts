import type { RecognitionResult } from '../../../api/client';
import { RESULT } from '../../../test/fakeServer';
import { resultHint, signerText } from '../describeResult';

const FALLBACK = "Sorry, I didn't catch that.";
const result = (r: Partial<RecognitionResult>): RecognitionResult => ({ ...RESULT, ...r });

describe('resultHint', () => {
  it('has no hint for a recognized sign', () => {
    expect(resultHint(RESULT)).toBeNull();
  });

  it('asks for a slower sign when hands were in view but the model was unsure', () => {
    const r = result({ status: 'low_confidence', speak_text: FALLBACK, hands_detected_ratio: 0.81 });
    expect(resultHint(r)).toBe('Ask the signer to sign again, a little slower.');
  });

  it('asks to keep hands in view when they were missing from part of the window', () => {
    const r = result({ status: 'low_confidence', speak_text: FALLBACK, hands_detected_ratio: 0.4 });
    expect(resultHint(r)).toContain('Keep both hands in view');
  });

  it('points at the lens or lighting when almost nothing was seen', () => {
    expect(resultHint(result({ status: 'no_hands', predictions: [], hands_detected_ratio: 0.05 }))).toContain(
      'lens is uncovered',
    );
    expect(resultHint(result({ status: 'no_hands', predictions: [], hands_detected_ratio: undefined }))).toContain(
      'lens is uncovered',
    );
    expect(resultHint(result({ status: 'no_hands', predictions: [], hands_detected_ratio: 0.3 }))).toBe(
      'Keep both hands in view of the camera, then try again.',
    );
  });
});

describe('signerText', () => {
  it('shows the recognized word and invites a correction', () => {
    expect(signerText(RESULT)).toEqual({
      lead: 'The app read your sign as',
      main: 'thank you',
      foot: 'If that is wrong, please sign it again.',
    });
  });

  it('never shows a guess for an unsure result', () => {
    const r = result({ status: 'low_confidence', speak_text: FALLBACK, hands_detected_ratio: 0.9 });
    const text = signerText(r);
    expect(text.main).toBe('Please sign again.');
    expect(JSON.stringify(text)).not.toContain('thank you');
  });
});
