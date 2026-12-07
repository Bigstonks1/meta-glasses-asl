import type { LandmarkFrame } from '../../../api/client';
import { latencyLog } from '../../../features/telemetry/latencyLog';
import { memoryStorage } from '../../../test/memoryStorage';
import { SEGMENT_CASES } from '../../../test/segmentFixture';
import type { LandmarkedFrame } from '../../landmarkingSource';
import { FALLBACK_PHRASE } from '../decide';
import type { PhoneClassifier } from '../phoneClassifier';
import { phoneStreamApi } from '../phoneStream';

const byName = (start: string) => {
  const c = SEGMENT_CASES.find((x) => x.name.startsWith(start));
  if (!c) throw new Error(`No fixture case ${start}`);
  return c;
};

function fakeClassifier(logits: number[] = [0, 10]): PhoneClassifier & { logits: jest.Mock } {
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
    logits: jest.fn(async () => logits),
  };
}

const landmarked = (frames: LandmarkFrame[], size: [number, number]): LandmarkedFrame[] =>
  frames.map((landmarks) => ({ uri: `f${landmarks.t_ms}.jpg`, t_ms: landmarks.t_ms, landmarks, size }));

async function listen(classifier: PhoneClassifier, frames: LandmarkedFrame[], chunk = 7) {
  const log = latencyLog(memoryStorage());
  const api = phoneStreamApi(classifier, log);
  const session = await api.createSession({ source: 'glasses', fps: 15, top_k: 3, store_landmarks: false });
  const results = [];
  for (let seq = 0; seq * chunk < frames.length; seq++) {
    const part = frames.slice(seq * chunk, (seq + 1) * chunk);
    const meta = { seq, fps: 15, frame_timestamps_ms: part.map((f) => f.t_ms) };
    const { result } = await api.postChunk(session.session_id, meta, part);
    if (result) results.push(result);
  }
  const final = await api.endSession(session.session_id);
  return { session, results, final, api, log };
}

it('finds the same signs as the server segmenter and recognizes each on the phone', async () => {
  const { frames, size, spans } = byName('portrait');
  const classifier = fakeClassifier();

  const { session, results, final } = await listen(classifier, landmarked(frames, size ?? [360, 640]));

  const segments = [...results.flatMap((r) => r.segments), ...final.segments];
  expect(session.recommended_chunk_ms).toBeLessThanOrEqual(500);
  expect(segments.map((s) => [s.start_ms, s.end_ms])).toEqual(spans.map((s) => [s.start_ms, s.end_ms]));
  expect(segments.map((s) => s.speak_text)).toEqual(['thank you', 'thank you']);
  expect(classifier.logits).toHaveBeenCalledTimes(spans.length);
  expect((classifier.logits.mock.calls[0] as [Float32Array])[0]).toHaveLength(4 * 3 * 2);
  expect(results.some((r) => r.signing)).toBe(true);
});

it('a sign still in progress is recognized when listening stops', async () => {
  const { frames, spans } = byName('no size');

  const { results, final } = await listen(fakeClassifier(), landmarked(frames, [640, 480]));

  expect(results.flatMap((r) => r.segments)).toEqual([]);
  expect(final.signing).toBe(false);
  expect(final.segments.map((s) => [s.start_ms, s.end_ms])).toEqual(spans.map((s) => [s.start_ms, s.end_ms]));
});

it('says the fallback phrase for an unsure sign, as the server does', async () => {
  const { frames, size } = byName('portrait');

  const { results } = await listen(fakeClassifier([0, 0.1]), landmarked(frames, size ?? [360, 640]));

  const segments = results.flatMap((r) => r.segments);
  expect(segments.length).toBeGreaterThan(0);
  expect(segments.every((s) => s.status === 'low_confidence' && s.speak_text === FALLBACK_PHRASE)).toBe(true);
});

it('frames without a body are not sent, and a repeated chunk adds nothing', async () => {
  const { frames, size } = byName('portrait');
  const classifier = fakeClassifier();
  const api = phoneStreamApi(classifier, latencyLog(memoryStorage()));
  const session = await api.createSession({ source: 'glasses', fps: 15, top_k: 3, store_landmarks: false });
  const all = landmarked(frames, size ?? [360, 640]);
  const noBody: LandmarkedFrame = { uri: 'x.jpg', t_ms: 1, landmarks: null, size: [360, 640] };

  const empty = await api.postChunk(session.session_id, { seq: 0, fps: 15, frame_timestamps_ms: [1] }, [noBody]);
  for (let i = 0; i < all.length; i += 10) {
    const part = all.slice(i, i + 10);
    await api.postChunk(session.session_id, { seq: i, fps: 15, frame_timestamps_ms: [] }, part);
    await api.postChunk(session.session_id, { seq: i, fps: 15, frame_timestamps_ms: [] }, part); // a retry
  }
  await api.endSession(session.session_id);

  expect(empty.result).toBeNull();
  expect(classifier.logits).toHaveBeenCalledTimes(2);
});

it('telemetry from listening on the phone is saved there, labelled with the model', async () => {
  const { frames, size } = byName('portrait');
  const { api, log } = await listen(fakeClassifier(), landmarked(frames, size ?? [360, 640]));
  const report = { request_id: 'r', source: 'glasses', mode: 'stream', segment_id: 'seg_1', capture_start_ms_epoch: 1, capture_end_ms_epoch: 2, request_sent_ms_epoch: 3, response_received_ms_epoch: 4 } as const;

  await api.reportLatency(report);

  expect(await log.list()).toEqual([{ model_id: 'phone-test', report }]);
});
