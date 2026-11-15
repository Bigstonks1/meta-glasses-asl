import { createMockSource } from '../mock';

const URIS = ['a.jpg', 'b.jpg', 'c.jpg'];

function clock(start = 1_000_000) {
  let t = start;
  return { now: () => t, advance: (ms: number) => (t += ms) };
}

describe('mock frame source', () => {
  it('replays frames at 15 fps for the length of the window', async () => {
    const c = clock();
    const source = createMockSource({ now: c.now, load: async () => URIS });
    await source.start();
    c.advance(2000);
    const capture = await source.stop();

    expect(source.kind).toBe('mock');
    expect(capture.fps).toBe(15);
    expect(capture.frames).toHaveLength(30);
    expect(capture.frames[0]).toEqual({ uri: 'a.jpg', t_ms: 0 });
    expect(capture.frames[3]).toEqual({ uri: 'a.jpg', t_ms: 200 }); // loops over the bundled frames
    expect(capture.sourceResolution).toEqual([480, 640]);
  });

  it('returns at least 8 frames for a very short tap', async () => {
    const c = clock();
    const source = createMockSource({ now: c.now, load: async () => URIS });
    await source.start();
    c.advance(100);
    const capture = await source.stop();
    expect(capture.frames).toHaveLength(8);
  });

  it('loads the bundled synthetic frames by default', async () => {
    const source = createMockSource();
    await source.start();
    const capture = await source.stop();
    expect(capture.frames.length).toBeGreaterThanOrEqual(8);
    expect(typeof capture.frames[0].uri).toBe('string');
  });

  it('streams the bundled frames in a loop at 15 fps until stopped', async () => {
    jest.useFakeTimers();
    try {
      const source = createMockSource({ load: async () => URIS });
      const frames: { uri: string; t_ms: number }[] = [];
      const info = await source.startStream((f) => frames.push(f), () => {});
      expect(info).toEqual({ fps: 15, sourceResolution: [480, 640] });
      jest.advanceTimersByTime(1000);
      await source.stopStream();
      jest.advanceTimersByTime(1000);

      expect(frames.length).toBeGreaterThanOrEqual(14);
      expect(frames.length).toBeLessThanOrEqual(15);
      expect(frames[0]).toEqual({ uri: 'a.jpg', t_ms: 0 });
      expect(frames[4]).toEqual({ uri: 'b.jpg', t_ms: 267 });
    } finally {
      jest.useRealTimers();
    }
  });
});
