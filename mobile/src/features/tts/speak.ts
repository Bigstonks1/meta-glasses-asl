import * as Speech from 'expo-speech';

/**
 * Speaks `text` exactly as given (the server's `speak_text`) through the current
 * audio route (the glasses, when paired over Bluetooth). Resolves with the epoch
 * ms when speech actually started, or undefined if it never did (telemetry then
 * omits tts_start_ms_epoch).
 */
export function speak(text: string, now: () => number = Date.now, timeoutMs = 3000): Promise<number | undefined> {
  return new Promise((resolve) => {
    const timer = setTimeout(() => resolve(undefined), timeoutMs);
    const finish = (value: number | undefined) => {
      clearTimeout(timer);
      resolve(value);
    };
    Speech.stop();
    Speech.speak(text, {
      language: 'en-US',
      onStart: () => finish(now()),
      onError: () => finish(undefined),
    });
  });
}
