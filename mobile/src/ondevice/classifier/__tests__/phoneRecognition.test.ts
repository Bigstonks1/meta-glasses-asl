import { createApiClient } from '../../../api/client';
import { runRecognitionWith } from '../../../features/recognize/runRecognition';
import type { FrameSource } from '../../../sources/types';
import { fakeServer } from '../../../test/fakeServer';
import type { LandmarkedFrame } from '../../landmarkingSource';
import { FALLBACK_PHRASE } from '../decide';
import type { PhoneClassifier } from '../phoneClassifier';
import { latencyLog } from '../../../features/telemetry/latencyLog';
import { memoryStorage } from '../../../test/memoryStorage';
import { onPhone, phoneChannel, phoneWindowSession } from '../phoneSession';

const POSE = Array.from({ length: 33 }, (_, i) => [0.4 + i / 100, 0.5, 0, 1]);
const HAND = Array.from({ length: 21 }, () => [0.5, 0.6, 0]);

function frame(i: number, hands: boolean): LandmarkedFrame {
  const t_ms = i * 66;
  return { uri: `f${i}.jpg`, t_ms, landmarks: { t_ms, pose: POSE, left_hand: null, right_hand: hands ? HAND : null }, size: [360, 640] };
}

/** A model that always ranks label 1 first, far above tau. */
function fakeClassifier(): PhoneClassifier & { logits: jest.Mock } {
  return {
    spec: {
      modelId: 'phone-test',
      input: 'pose',
      numFrames: 4,
      keypointIndices: [500, 501, 522],
      aspectRef: 4 / 3,
      confidenceThreshold: 0.9,
      labels: [
        { gloss: 'HELLO', english: 'hello' },
        { gloss: 'THANKYOU', english: 'thank you' },
      ],
    },
    logits: jest.fn(async () => [0, 10]),
  };
}

function source(opts: { canStream: boolean; hands: boolean }) {
  let onFrame: ((f: LandmarkedFrame) => void) | undefined;
  return {
    kind: 'glasses' as const,
    async start() {},
    async stop() {
      return { frames: Array.from({ length: 12 }, (_, i) => frame(i, opts.hands)), fps: 15 };
    },
    async startStream(handler: (f: LandmarkedFrame) => void) {
      if (!opts.canStream) throw new Error('no stream export');
      onFrame = handler;
      return { fps: 15 };
    },
    async stopStream() {
      onFrame = undefined;
    },
    releaseFrames() {},
    emit(n: number) {
      for (let i = 0; i < n; i++) onFrame?.(frame(i, opts.hands));
    },
  } satisfies FrameSource<LandmarkedFrame> & Record<string, unknown>;
}

function phoneDeps(classifier: PhoneClassifier, src: FrameSource<LandmarkedFrame>) {
  const server = fakeServer();
  const client = createApiClient({ baseUrl: 'http://localhost:4010', fetch: server.fetch });
  const speak = jest.fn(async () => 1);
  const log = latencyLog(memoryStorage());
  const deps = {
    client,
    source: src,
    sessionId: 'session',
    speak,
    ...onPhone(classifier, 3, log),
  };
  return { server, speak, deps, log };
}

it('a streamed window is recognized on the phone: nothing reaches the laptop, and its latency is saved on the phone', async () => {
  const classifier = fakeClassifier();
  const src = source({ canStream: true, hands: true });
  const { server, speak, deps, log } = phoneDeps(classifier, src);
  let stop: (r: 'finish') => void = () => {};
  const stopped = new Promise<'finish'>((r) => (stop = r));

  const run = runRecognitionWith(deps, stopped);
  await new Promise((r) => setTimeout(r, 10));
  src.emit(10);
  stop('finish');
  const outcome = await run;
  await outcome.telemetry;

  expect(speak).toHaveBeenCalledWith('thank you');
  expect(outcome.result).toMatchObject({ status: 'recognized', model_id: 'phone-test', hands_detected_ratio: 1 });
  expect(classifier.logits).toHaveBeenCalledTimes(1);
  expect(classifier.logits.mock.calls[0][0]).toHaveLength(4 * 3 * 2);
  expect(server.calls).toEqual([]);
  expect(await log.list()).toEqual([{ model_id: 'phone-test', report: outcome.latency }]);
});

it('a source that cannot stream is recognized on the phone after the window', async () => {
  const classifier = fakeClassifier();
  const { server, speak, deps } = phoneDeps(classifier, source({ canStream: false, hands: true }));

  const outcome = await runRecognitionWith(deps, Promise.resolve('finish'));
  await outcome.telemetry;

  expect(speak).toHaveBeenCalledWith('thank you');
  expect(server.calls).toEqual([]);
});

it('without hands the model is not run and the fallback phrase is spoken', async () => {
  const classifier = fakeClassifier();
  const { speak, deps } = phoneDeps(classifier, source({ canStream: false, hands: false }));

  const outcome = await runRecognitionWith(deps, Promise.resolve('finish'));

  expect(outcome.result.status).toBe('no_hands');
  expect(speak).toHaveBeenCalledWith(FALLBACK_PHRASE);
  expect(classifier.logits).not.toHaveBeenCalled();
});

it('the phone channel keeps each frame once and needs 8 frames, as the server', async () => {
  const classifier = fakeClassifier();
  const channel = await phoneChannel(classifier, 3)(phoneWindowSession('s', classifier));
  const frames = Array.from({ length: 5 }, (_, i) => frame(i, true).landmarks!);

  await channel.landmarks({ seq: 0, fps: 15, frames });
  await channel.landmarks({ seq: 1, fps: 15, frames }); // the same t_ms again

  await expect(channel.finishWindow({ seq: 2, fps: 15, frame_timestamps_ms: [] }, [])).rejects.toThrow('got 5');
});
