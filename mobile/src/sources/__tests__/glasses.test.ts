import { type DatNative, NOT_IN_BUILD, connectGlasses, createGlassesSource, glassesStatus } from '../glasses';

jest.mock('expo-file-system', () => ({ File: class { delete() {} } }));
jest.mock('expo-image-manipulator', () => ({ manipulateAsync: jest.fn(), SaveFormat: { JPEG: 'jpeg' } }));

type Listener = (p: unknown) => void;

/** A stand-in for the EMWDAT native module that streams on attach and answers each capturePhoto. */
function fakeDat(opts: { registered?: boolean; photoMs?: number; failOn?: 'attach' } = {}) {
  const listeners = new Map<string, Set<Listener>>();
  const emit = (event: string, payload: unknown) => listeners.get(event)?.forEach((fn) => fn(payload));
  let t = 1_000;
  let n = 0;
  const calls: string[] = [];
  const dat = {
    configure: jest.fn(async () => {}),
    getRegistrationStateAsync: jest.fn(async () => (opts.registered === false ? 'available' : 'registered')),
    startRegistration: jest.fn(async () => {}),
    checkPermissionStatus: jest.fn(async () => 'granted'),
    requestPermission: jest.fn(async () => 'granted'),
    getDevices: jest.fn(async () => [
      { identifier: 'd1', name: 'Oakley Meta HSTN', linkState: 'connected', deviceType: 'oakleyMetaHSTN' },
    ]),
    createSession: jest.fn(async () => 's1'),
    startSession: jest.fn(async () => {}),
    addCameraToSession: jest.fn(async () => {
      calls.push('attach');
      if (opts.failOn === 'attach') {
        setTimeout(() => emit('onStreamError', { type: 'hingesClosed' }), 0);
        return;
      }
      setTimeout(() => emit('onStreamStateChange', { sessionId: 's1', state: 'streaming' }), 0);
    }),
    removeCameraFromSession: jest.fn(async () => {
      calls.push('detach');
    }),
    capturePhoto: jest.fn(async () => {
      setTimeout(() => {
        t += opts.photoMs ?? 200;
        emit('onPhotoCaptured', { filePath: `/tmp/p${n++}.jpg`, width: 1440, height: 1920 });
      }, 0);
    }),
    addListener: jest.fn((event: string, fn: Listener) => {
      if (!listeners.has(event)) listeners.set(event, new Set());
      listeners.get(event)!.add(fn);
      return { remove: () => listeners.get(event)!.delete(fn) };
    }),
  };
  return { dat: dat as unknown as DatNative & typeof dat, now: () => t, calls, listeners };
}

const resize = async (uri: string) => `${uri}.small`;
const flush = () => new Promise((r) => setTimeout(r, 0));

describe('glasses source', () => {
  it('fails clearly when the DAT module is not in this build', async () => {
    await expect(createGlassesSource(null).start()).rejects.toThrow(NOT_IN_BUILD);
    expect(await glassesStatus(null)).toEqual({ ready: false, text: NOT_IN_BUILD });
  });

  it('attaches the camera for the window, captures photos with real t_ms, then detaches', async () => {
    const { dat, now, calls } = fakeDat({ photoMs: 250 });
    const source = createGlassesSource(dat, now, resize);
    await source.start();
    while (dat.capturePhoto.mock.calls.length < 5) await flush();
    const capture = await source.stop();

    expect(calls).toEqual(['attach', 'detach']);
    expect(capture.frames.slice(0, 2)).toEqual([
      { uri: 'file:///tmp/p0.jpg.small', t_ms: 0 },
      { uri: 'file:///tmp/p1.jpg.small', t_ms: 250 },
    ]);
    expect(capture.fps).toBe(4);
    expect(dat.addCameraToSession).toHaveBeenCalledWith('s1', { resolution: 'low', frameRate: 15 });
  });

  it('turns a stream error into a readable message and leaves no listeners behind', async () => {
    const { dat, now, listeners } = fakeDat({ failOn: 'attach' });
    const source = createGlassesSource(dat, now, resize);
    await expect(source.start()).rejects.toThrow('The glasses are folded');
    expect([...listeners.values()].every((s) => s.size === 0)).toBe(true);
  });

  it('reports status and starts registration through the Meta AI app', async () => {
    expect(await glassesStatus(fakeDat().dat)).toEqual({ ready: true, text: 'Ready: Oakley Meta HSTN.' });
    const { dat } = fakeDat({ registered: false });
    expect((await connectGlasses(dat)).text).toContain('Meta AI app');
    expect(dat.startRegistration).toHaveBeenCalled();
  });
});
