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
});
