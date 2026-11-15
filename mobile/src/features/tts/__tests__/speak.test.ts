import * as Speech from 'expo-speech';

import { createSpeechQueue, speakUtterance, type Utterance } from '../speak';

jest.mock('expo-speech', () => ({ speak: jest.fn(), stop: jest.fn() }));

describe('speech queue', () => {
  it('speaks in order and never starts the next text before the previous one is done', async () => {
    const log: string[] = [];
    const ends: (() => void)[] = [];
    const say = (text: string): Utterance => {
      log.push(`start ${text}`);
      return {
        started: Promise.resolve(log.length),
        done: new Promise<void>((r) => ends.push(() => (log.push(`end ${text}`), r()))),
      };
    };
    const queue = createSpeechQueue(say);
    const a = queue.enqueue('one');
    const b = queue.enqueue('two');
    await a;
    await Promise.resolve();
    expect(log).toEqual(['start one']);
    ends[0]();
    await b;
    expect(log).toEqual(['start one', 'end one', 'start two']);
  });

  it('speakUtterance does not cut off earlier speech and finishes on onDone', async () => {
    const speakMock = Speech.speak as jest.Mock;
    const u = speakUtterance('thank you', () => 42);
    const opts = speakMock.mock.calls[0][1];
    expect(speakMock.mock.calls[0][0]).toBe('thank you');
    expect(Speech.stop).not.toHaveBeenCalled();
    opts.onStart();
    await expect(u.started).resolves.toBe(42);
    opts.onDone();
    await expect(u.done).resolves.toBeUndefined();
  });
});
