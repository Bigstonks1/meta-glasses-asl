import { RESULT } from '../../test/fakeServer';
import { describeComparison } from '../deviceRecognition';

test('the debug line says how far apart the landmarks were and what each side gave', () => {
  const line = describeComparison({
    request_id: 'r',
    frames: 30,
    distance: { pose: 0.0123, left_hand: null, right_hand: 0.04 },
    hand_agreement: 0.9,
    hands_detected_ratio: { server: 0.95, client: 0.85 },
    server: RESULT,
    from_client_landmarks: { ...RESULT, speak_text: "Sorry, I didn't catch that." },
  });

  expect(line).toBe(
    'Phone vs laptop (30 frames): distance pose 0.012, left -, right 0.040; ' +
      'hands agree 90% (laptop 95%, phone 85%); ' +
      `laptop said "thank you", phone landmarks gave "Sorry, I didn't catch that."`,
  );
});
