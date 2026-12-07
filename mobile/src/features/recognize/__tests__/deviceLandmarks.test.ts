import { createApiClient } from '../../../api/client';
import type { LandmarkedFrame } from '../../../ondevice/landmarkingSource';
import type { FrameSource } from '../../../sources/types';
import { fakeServer } from '../../../test/fakeServer';
import { runRecognitionWith } from '../runRecognition';
import { landmarkUploader } from '../uploader';

const SESSION = '4b7c8a1e-2f3d-4e5f-9a6b-7c8d9e0f1a2b';
const POSE = Array.from({ length: 33 }, () => [0.5, 0.5, 0, 1]);

/** Device frames: every third has no body (no pose). */
function frame(i: number): LandmarkedFrame {
  const t_ms = i * 66;
  const landmarks = i % 3 === 2 ? null : { t_ms, pose: POSE, left_hand: null, right_hand: null };
  return { uri: `f${i}.jpg`, t_ms, landmarks, size: [360, 640] };
}

function landmarkedSource(opts: { canStream: boolean }) {
  let onFrame: ((f: LandmarkedFrame) => void) | undefined;
  let next = 0;
  return {
    kind: 'glasses' as const,
    async start() {},
    async stop() {
      return { frames: Array.from({ length: 12 }, (_, i) => frame(i)), fps: 15 };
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
      for (let i = 0; i < n; i++, next++) onFrame?.(frame(next));
    },
  } satisfies FrameSource<LandmarkedFrame> & Record<string, unknown>;
}

async function until(check: () => boolean) {
  for (let i = 0; i < 200 && !check(); i++) await new Promise((r) => setTimeout(r, 5));
  if (!check()) throw new Error('condition not met');
}

type Chunk = { seq: number; frames: { t_ms: number }[]; source_resolution?: number[] };

it('a window of device landmarks goes as landmark chunks, without JPEGs, and is spoken', async () => {
  const server = fakeServer();
  const client = createApiClient({ baseUrl: 'http://localhost:4010', fetch: server.fetch });
  const speak = jest.fn(async () => 1);
  const source = landmarkedSource({ canStream: true });
  let stop: (r: 'finish') => void = () => {};
  const stopped = new Promise<'finish'>((r) => (stop = r));

  const run = runRecognitionWith({ client, source, sessionId: SESSION, speak, uploader: landmarkUploader }, stopped);
  await until(() => server.calls.some((c) => c.path === '/v1/sessions'));
  source.emit(9);
  await until(() => server.calls.some((c) => c.path.endsWith('/landmarks')));
  source.emit(6);
  stop('finish');
  const outcome = await run;

  const paths = server.calls.map((c) => c.path);
  expect(paths.some((p) => p.endsWith('/frames'))).toBe(false);
  expect(paths.filter((p) => p.startsWith('/v1/sessions/sess-1/')).at(-1)).toBe('/v1/sessions/sess-1/recognize');
  const chunks = server.calls.filter((c) => c.path.endsWith('/landmarks')).map((c) => c.body as Chunk);
  expect(chunks.map((c) => c.seq)).toEqual(chunks.map((_, i) => i));
  const sent = chunks.flatMap((c) => c.frames.map((f) => f.t_ms / 66));
  expect(sent).toEqual([0, 1, 3, 4, 6, 7, 9, 10, 12, 13]); // frames without a body are not sent
  expect(chunks[0].source_resolution).toEqual([360, 640]);
  const finish = server.calls.find((c) => c.path.endsWith('/recognize'))?.body as { meta: { seq: number } };
  expect(finish.meta.seq).toBe(chunks.length);
  expect(speak).toHaveBeenCalledWith('thank you');
  expect(outcome.latency.frame_count).toBe(15);
});

it('a source that cannot stream sends one landmarks request after the window', async () => {
  const server = fakeServer();
  const client = createApiClient({ baseUrl: 'http://localhost:4010', fetch: server.fetch });
  const source = landmarkedSource({ canStream: false });

  await runRecognitionWith(
    { client, source, sessionId: SESSION, speak: async () => 1, uploader: landmarkUploader },
    Promise.resolve('finish'),
  );

  const req = server.calls.find((c) => c.path === '/v1/recognize/landmarks')?.body as Chunk & { top_k: number };
  expect(req.frames).toHaveLength(8);
  expect(req.source_resolution).toEqual([360, 640]);
  expect(req.top_k).toBe(3);
});
