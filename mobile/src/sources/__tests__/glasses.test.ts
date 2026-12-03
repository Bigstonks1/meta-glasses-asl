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
    startSession: jest.fn(async (id: string) => {
      setTimeout(() => emit('onDeviceSessionStateChange', { sessionId: id, state: 'started' }), 0);
    }),
    stopSession: jest.fn(async () => {}),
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

  it('requests the chosen stream resolution', async () => {
    const { dat, now } = fakeDat({ photoMs: 250 });
    const source = createGlassesSource(dat, now, resize, 'high');
    await source.start();
    await source.stop();
    expect(dat.addCameraToSession).toHaveBeenCalledWith('s1', { resolution: 'high', frameRate: 15 });
  });

  it('turns a stream error into a readable message and leaves no listeners behind', async () => {
    const { dat, now, listeners } = fakeDat({ failOn: 'attach' });
    const source = createGlassesSource(dat, now, resize);
    await expect(source.start()).rejects.toThrow('The glasses are folded');
    expect([...listeners.values()].every((s) => s.size === 0)).toBe(true);
  });

  it('drops a session after a stream error so the next window opens a fresh one', async () => {
    const failing = fakeDat({ failOn: 'attach' });
    await expect(createGlassesSource(failing.dat, failing.now, resize).start()).rejects.toThrow();
    expect(failing.dat.stopSession).toHaveBeenCalledWith('s1');

    const ok = fakeDat();
    await createGlassesSource(ok.dat, ok.now, resize).start();
    expect(ok.dat.createSession).toHaveBeenCalledWith('d1');
  });

  it('uses stream frames when the patched build can export them, and turns export off after', async () => {
    const { dat, calls, listeners } = fakeDat();
    let timer: ReturnType<typeof setInterval> | undefined;
    let i = 0;
    let t = 5_000;
    const streamDat = Object.assign(dat, {
      setFrameExport: jest.fn(async (on: boolean) => {
        clearInterval(timer);
        if (on) {
          timer = setInterval(() => {
            t += 66;
            const frame = { timestamp: t, width: 360, height: 640, filePath: `/tmp/f${i++}.jpg` };
            [...(listeners.get('onVideoFrame') ?? [])].forEach((fn) => fn(frame));
          }, 1);
        }
      }),
    });
    const source = createGlassesSource(streamDat, () => t, resize);
    await source.start();
    while (i < 10) await flush();
    const capture = await source.stop();

    expect(streamDat.setFrameExport.mock.calls).toEqual([[true], [false]]);
    expect(dat.capturePhoto).not.toHaveBeenCalled();
    expect(calls).toEqual(['attach', 'detach']);
    expect(capture.frames.length).toBeGreaterThanOrEqual(10);
    expect(capture.frames[0]).toEqual({ uri: 'file:///tmp/f0.jpg', t_ms: 0 }); // not re-encoded
    expect(capture.frames[1].t_ms).toBe(66);
    expect(listeners.get('onVideoFrame')?.size ?? 0).toBe(0);
  });

  it('streams exported frames on the session clock until stopStream, then detaches', async () => {
    const { dat, calls, listeners } = fakeDat();
    let t = 5_000;
    const emitFrame = (n: number) =>
      [...(listeners.get('onVideoFrame') ?? [])].forEach((fn) =>
        fn({ timestamp: t, width: 360, height: 640, filePath: `/tmp/s${n}.jpg` }),
      );
    const streamDat = Object.assign(dat, {
      setFrameExport: jest.fn(async (on: boolean) => {
        if (on) setTimeout(() => emitFrame(0), 0);
      }),
    });
    const source = createGlassesSource(streamDat, () => t, resize);
    const frames: { uri: string; t_ms: number }[] = [];
    const onError = jest.fn();
    await expect(source.startStream((f) => frames.push(f), onError)).resolves.toEqual({ fps: 15 });
    t += 70;
    emitFrame(1);
    await source.stopStream();
    emitFrame(2); // after stop: ignored

    expect(frames).toEqual([
      { uri: 'file:///tmp/s0.jpg', t_ms: 0 },
      { uri: 'file:///tmp/s1.jpg', t_ms: 70 },
    ]);
    expect(streamDat.setFrameExport.mock.calls).toEqual([[true], [false]]);
    expect(calls).toEqual(['attach', 'detach']);
    expect(listeners.get('onVideoFrame')?.size ?? 0).toBe(0);
    expect(listeners.get('onStreamError')?.size ?? 0).toBe(0);
    expect(dat.stopSession).not.toHaveBeenCalled(); // the device session stays open
    expect(onError).not.toHaveBeenCalled();
  });

  it('reports a stream error mid-stream through onError', async () => {
    const { dat, listeners } = fakeDat();
    const streamDat = Object.assign(dat, {
      setFrameExport: jest.fn(async (on: boolean) => {
        if (on) {
          setTimeout(() =>
            listeners.get('onVideoFrame')?.forEach((fn) => fn({ timestamp: 1, width: 1, height: 1, filePath: '/tmp/a.jpg' })),
          );
        }
      }),
    });
    const source = createGlassesSource(streamDat, () => 0, resize);
    const onError = jest.fn();
    await source.startStream(() => {}, onError);
    listeners.get('onStreamError')?.forEach((fn) => fn({ type: 'thermalCritical' }));
    await flush();
    expect(onError.mock.calls[0][0].message).toContain('too hot');
    await source.stopStream();
    expect(dat.stopSession).toHaveBeenCalled(); // a broken session is dropped
  });

  it('refuses to stream without the export patch', async () => {
    const { dat, now } = fakeDat();
    await expect(createGlassesSource(dat, now, resize).startStream(() => {}, () => {})).rejects.toThrow(
      'Always listening needs the glasses video export',
    );
  });

  it('does not open the window until the first stream frame arrives', async () => {
    const { dat, listeners } = fakeDat();
    let on = false;
    const streamDat = Object.assign(dat, {
      setFrameExport: jest.fn(async (enabled: boolean) => {
        on = enabled;
      }),
    });
    let started = false;
    const source = createGlassesSource(streamDat, () => 0, resize);
    const starting = source.start().then(() => (started = true));
    for (let k = 0; k < 20; k++) await flush();
    expect(on).toBe(true); // export is on and the stream is up, but no frame yet
    expect(started).toBe(false);

    listeners.get('onVideoFrame')?.forEach((fn) => fn({ timestamp: 1, width: 360, height: 640, filePath: '/tmp/a.jpg' }));
    await starting;
    expect(started).toBe(true);
    const capture = await source.stop();
    expect(capture.frames[0].uri).toBe('file:///tmp/a.jpg');
  });

  it('says the glasses are folded before opening a session when the hinge is closed', async () => {
    const { dat, now } = fakeDat();
    dat.getDevices.mockResolvedValue([
      { identifier: 'd1', name: 'Oakley Meta HSTN', linkState: 'connected', deviceType: 'oakleyMetaHSTN', hingeState: 'closed' },
    ] as never);
    await expect(createGlassesSource(dat, now, resize).start()).rejects.toThrow('The glasses are folded');
    expect(dat.createSession).not.toHaveBeenCalled();
  });

  it('says the glasses are folded when they were folded while the camera was starting', async () => {
    const { dat, now } = fakeDat();
    let hingeState = 'open';
    dat.getDevices.mockImplementation(async () => [
      { identifier: 'd1', name: 'Oakley Meta HSTN', linkState: 'connected', deviceType: 'oakleyMetaHSTN', hingeState },
    ]);
    dat.addCameraToSession.mockImplementationOnce(async () => {
      hingeState = 'closed';
      throw new Error('no eligible device');
    });
    await expect(createGlassesSource(dat, now, resize).start()).rejects.toThrow('The glasses are folded');
  });

  it('reports status and starts registration through the Meta AI app', async () => {
    expect(await glassesStatus(fakeDat().dat)).toEqual({ ready: true, text: 'Ready: Oakley Meta HSTN.' });
    const { dat } = fakeDat({ registered: false });
    expect((await connectGlasses(dat)).text).toContain('Meta AI app');
    expect(dat.startRegistration).toHaveBeenCalled();
  });
});
