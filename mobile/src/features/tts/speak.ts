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
    void Speech.stop();
    Speech.speak(text, {
      language: 'en-US',
      onStart: () => finish(now()),
      onError: () => finish(undefined),
    });
  });
}

/** One utterance: `started` as for speak(), `done` once it has finished (or can be assumed to have). */
export type Utterance = { started: Promise<number | undefined>; done: Promise<void> };

/**
 * Like speak(), but never cuts off earlier speech, and also reports when it ends.
 * `done` resolves on finish, stop or error, if speech never started, or after
 * `maxMs` (a missed end event must not stall the queue).
 */
export function speakUtterance(
  text: string,
  now: () => number = Date.now,
  startTimeoutMs = 3000,
  maxMs = 10000,
): Utterance {
  let ended: () => void = () => {};
  const done = new Promise<void>((resolve) => {
    const timer = setTimeout(resolve, maxMs);
    ended = () => {
      clearTimeout(timer);
      resolve();
    };
  });
  const started = new Promise<number | undefined>((resolve) => {
    const timer = setTimeout(() => {
      resolve(undefined);
      ended();
    }, startTimeoutMs);
    const finish = (value: number | undefined) => {
      clearTimeout(timer);
      resolve(value);
    };
    Speech.speak(text, {
      language: 'en-US',
      onStart: () => finish(now()),
      onDone: ended,
      onStopped: ended,
      onError: () => {
        finish(undefined);
        ended();
      },
    });
  });
  return { started, done };
}

/**
 * Speaks texts one after another, in the order given, so speech never overlaps
 * (always-on listening can find several signs in one response). enqueue()
 * resolves with that utterance's start time, as speak() does.
 */
export function createSpeechQueue(say: (text: string) => Utterance = (text) => speakUtterance(text)) {
  let tail: Promise<void> = Promise.resolve();
  return {
    enqueue(text: string): Promise<number | undefined> {
      const turn = tail.then(() => say(text));
      tail = turn.then(
        (u) => u.done,
        () => {},
      );
      return turn.then((u) => u.started);
    },
  };
}

export type SpeechQueue = ReturnType<typeof createSpeechQueue>;
