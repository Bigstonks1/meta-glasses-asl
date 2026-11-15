import { CAMERA_NOT_READY, createPhoneCameraSource } from '../phoneCamera';

const mockDeleted: string[] = [];
jest.mock('expo-file-system', () => ({
  File: class {
    mockUri: string;
    constructor(mockUri: string) {
      this.mockUri = mockUri;
    }
    delete() {
      mockDeleted.push(this.mockUri);
    }
  },
}));
jest.mock('expo-image-manipulator', () => ({ manipulateAsync: jest.fn(), SaveFormat: { JPEG: 'jpeg' } }));

beforeEach(() => {
  mockDeleted.length = 0;
});

/** A camera whose stills take `ms` each on a fake clock; optionally fails on shot `failAt`. */
function fakeCamera(ms: number, failAt?: number) {
  let t = 5_000;
  let n = 0;
  const camera = {
    takePictureAsync: jest.fn(async () => {
      await new Promise((r) => setTimeout(r, 0)); // yield like a real capture does
      if (n === failAt) throw new Error('Camera is not running');
      t += ms;
      return { uri: `shot${n++}.jpg`, width: 1920, height: 1080, format: 'jpg' as const };
    }),
  };
  return { camera, now: () => t };
}

const resize = async (uri: string) => `small-${uri}`;
const flush = () => new Promise((r) => setTimeout(r, 0));

describe('phone camera source', () => {
  it('reports real t_ms from the first frame and the measured fps', async () => {
    const { camera, now } = fakeCamera(250); // 4 fps
    const source = createPhoneCameraSource(() => camera as never, now, resize);
    await source.start();
    while (camera.takePictureAsync.mock.calls.length < 5) await flush();
    const capture = await source.stop();

    expect(capture.frames.length).toBeGreaterThanOrEqual(5);
    expect(capture.frames.slice(0, 3)).toEqual([
      { uri: 'small-shot0.jpg', t_ms: 0 },
      { uri: 'small-shot1.jpg', t_ms: 250 },
      { uri: 'small-shot2.jpg', t_ms: 500 },
    ]);
    expect(capture.fps).toBe(4);
    expect(capture.sourceResolution).toEqual([1920, 1080]);

    await capture.cleanup?.();
    expect(mockDeleted).toContain('shot0.jpg');
    expect(mockDeleted).toContain('small-shot0.jpg');
  });

  it('fails fast when the camera is not mounted or permission was denied', async () => {
    const source = createPhoneCameraSource(() => null, Date.now, resize, 200);
    await expect(source.start()).rejects.toThrow(CAMERA_NOT_READY);
  });

  it('turns a camera error mid-window into a readable error and deletes what it took', async () => {
    const { camera, now } = fakeCamera(100, 2);
    const source = createPhoneCameraSource(() => camera as never, now, resize);
    await source.start();
    while (camera.takePictureAsync.mock.calls.length < 3) await flush();
    await expect(source.stop()).rejects.toThrow('The phone camera stopped: Camera is not running');
    expect(mockDeleted).toEqual(['shot0.jpg', 'shot1.jpg']);
  });

  it('streams small copies in order on the session clock and deletes each original', async () => {
    const { camera, now } = fakeCamera(100);
    const source = createPhoneCameraSource(() => camera as never, now, resize);
    const frames: { uri: string; t_ms: number }[] = [];
    const onError = jest.fn();
    const info = await source.startStream((f) => frames.push(f), onError);
    expect(info).toEqual({ fps: 15, sourceResolution: [1920, 1080] });
    while (frames.length < 4) await flush();
    await source.stopStream();

    expect(frames.slice(0, 3)).toEqual([
      { uri: 'small-shot0.jpg', t_ms: 0 },
      { uri: 'small-shot1.jpg', t_ms: 100 },
      { uri: 'small-shot2.jpg', t_ms: 200 },
    ]);
    expect(mockDeleted).toEqual(expect.arrayContaining(['shot0.jpg', 'shot1.jpg', 'shot2.jpg']));
    expect(mockDeleted).not.toContain('small-shot0.jpg');
    source.releaseFrames(frames);
    expect(mockDeleted).toContain('small-shot0.jpg');
    expect(onError).not.toHaveBeenCalled();
    const calls = camera.takePictureAsync.mock.calls.length;
    for (let k = 0; k < 5; k++) await flush();
    expect(camera.takePictureAsync.mock.calls.length).toBe(calls); // stopped
  });

  it('reports a camera failure mid-stream through onError', async () => {
    const { camera, now } = fakeCamera(100, 2);
    const source = createPhoneCameraSource(() => camera as never, now, resize);
    const onError = jest.fn();
    await source.startStream(() => {}, onError);
    while (onError.mock.calls.length === 0) await flush();
    expect(onError.mock.calls[0][0].message).toBe('The phone camera stopped: Camera is not running');
    await source.stopStream();
  });
});
