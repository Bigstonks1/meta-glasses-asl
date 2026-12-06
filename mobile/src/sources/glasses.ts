import { requireOptionalNativeModule } from 'expo';

import { deleteFiles, downsize } from './phoneCamera';
import type { Capture, Frame, FrameSource, GlassesResolution, StreamInfo } from './types';

/**
 * Oakley Meta HSTN frames through `@chrisgocode/expo-meta-wearables-dat` (v2.2,
 * Meta Wearables DAT SDK 1.0). We talk to its native module ("EMWDAT") directly
 * via requireOptionalNativeModule, so this file bundles and fails with a clear
 * message when the package isn't installed (the Android, web and Jest builds).
 *
 * The stock wrapper never hands stream frames to JS: `onVideoFrame` carries only
 * { timestamp, width, height }. Our patch (patches/, applied by postinstall)
 * adds `setFrameExport(true)`, after which each stream frame (<= 15 fps) arrives
 * as a <= 1280 px temp JPEG in `onVideoFrame.filePath`; that is what a window
 * collects. Builds without the patch fall back to a loop of `capturePhoto()`
 * calls, which managed only ~1 photo/s on HSTN in the spike. t_ms and fps are
 * measured, as for the phone camera.
 *
 * The device session stays open between windows. The camera (and the glasses'
 * capture LED) is attached only for the window: start() attaches it and waits
 * for `streaming`, stop() detaches it.
 */

type Sub = { remove(): void };
type Photo = { filePath: string; width?: number; height?: number };
type Device = {
  identifier: string;
  name: string;
  linkState: string;
  deviceType: string;
  compatibility?: string;
  hingeState?: string;
  donState?: string;
};

/** The subset of the EMWDAT native module we use (names from its src/EMWDATModule.ts). */
export type DatNative = {
  configure(): Promise<void>;
  getRegistrationStateAsync(): Promise<string>;
  startRegistration(): Promise<void>;
  checkPermissionStatus(permission: 'camera'): Promise<string>;
  requestPermission(permission: 'camera'): Promise<string>;
  getDevices(): Promise<Device[]>;
  createSession(deviceId?: string): Promise<string>;
  startSession(sessionId: string): Promise<void>;
  stopSession(sessionId: string): Promise<void>;
  addCameraToSession(
    sessionId: string,
    config: { resolution: 'low' | 'medium' | 'high'; frameRate: number },
  ): Promise<void>;
  removeCameraFromSession(sessionId: string): Promise<void>;
  capturePhoto(format: 'jpeg'): Promise<unknown>;
  /** Only in builds with patches/@chrisgocode+expo-meta-wearables-dat+2.2.0.patch. */
  setFrameExport?(enabled: boolean): Promise<void>;
  addListener(event: 'onPhotoCaptured', fn: (p: Photo) => void): Sub;
  addListener(
    event: 'onVideoFrame',
    fn: (p: { timestamp: number; width: number; height: number; filePath?: string }) => void,
  ): Sub;
  addListener(event: 'onStreamStateChange', fn: (p: { sessionId: string; state: string }) => void): Sub;
  addListener(event: 'onStreamError', fn: (p: { type: string }) => void): Sub;
  addListener(event: 'onDeviceSessionStateChange', fn: (p: { sessionId: string; state: string }) => void): Sub;
};

export const NOT_IN_BUILD = 'The glasses camera is not part of this build. Switch to the phone camera in Settings.';

export const NO_STREAM_EXPORT =
  'Always listening needs the glasses video export, which this build does not have. Use Listen instead.';

const STREAM_START_TIMEOUT_MS = 10_000;
const SESSION_START_TIMEOUT_MS = 10_000;
const FIRST_FRAME_TIMEOUT_MS = 5_000;
const PHOTO_TIMEOUT_MS = 3_000;

const STREAM_ERRORS: Record<string, string> = {
  deviceNotFound: 'No glasses found. Open the Meta AI app and check they are paired.',
  deviceNotConnected: 'The glasses are not connected. Unfold them and put them on.',
  permissionDenied: 'Camera access on the glasses was denied. Use Connect glasses in Settings.',
  hingesClosed: 'The glasses are folded. Unfold them to use the camera.',
  thermalCritical: 'The glasses are too hot to stream. Let them cool down.',
  timeout: 'The glasses camera did not respond in time.',
  videoStreamingError: 'The glasses video stream dropped. Tap Listen again.',
};

export function getDat(): DatNative | null {
  return requireOptionalNativeModule<DatNative>('EMWDAT');
}

export type GlassesStatus = { ready: boolean; text: string };

const message = (e: unknown) => `Glasses error: ${e instanceof Error ? e.message : String(e)}`;

/** One line for Settings: is everything in place to capture from the glasses? */
export async function glassesStatus(dat: DatNative | null = getDat()): Promise<GlassesStatus> {
  if (!dat) return { ready: false, text: NOT_IN_BUILD };
  try {
    await dat.configure();
    if ((await dat.getRegistrationStateAsync()) !== 'registered') {
      return { ready: false, text: 'Not connected yet. Tap Connect glasses; the Meta AI app will open.' };
    }
    if ((await dat.checkPermissionStatus('camera')) !== 'granted') {
      return { ready: false, text: 'Connected, but the glasses camera is not allowed yet. Tap Connect glasses.' };
    }
    const device = (await dat.getDevices()).find((d) => d.linkState === 'connected');
    if (!device) return { ready: false, text: 'Registered, but no glasses are connected right now.' };
    // Spike diagnostics: the SDK only opens sessions on `compatible` devices.
    const detail = [device.compatibility, device.hingeState, device.donState].filter(Boolean).join(', ');
    return { ready: true, text: `Ready: ${device.name}${detail ? ` (${detail})` : ''}.` };
  } catch (e) {
    return { ready: false, text: message(e) };
  }
}

/** Registers with the Meta AI app (it opens, then returns here), then asks for the glasses camera. */
export async function connectGlasses(dat: DatNative | null = getDat()): Promise<GlassesStatus> {
  if (!dat) return { ready: false, text: NOT_IN_BUILD };
  try {
    await dat.configure();
    if ((await dat.getRegistrationStateAsync()) !== 'registered') {
      await dat.startRegistration();
      return { ready: false, text: 'Finish in the Meta AI app, come back, then tap Connect glasses again.' };
    }
    if ((await dat.checkPermissionStatus('camera')) !== 'granted') await dat.requestPermission('camera');
  } catch (e) {
    return { ready: false, text: message(e) };
  }
  return glassesStatus(dat);
}

/**
 * Resolves with the first event `accept` takes; rejects with `timeoutMessage` after
 * `ms`, or as soon as `failed` rejects (a stream error). Always unsubscribes.
 */
function nextEvent<T>(
  subscribe: (fn: (v: T) => void) => Sub,
  failed: Promise<never>,
  ms: number,
  timeoutMessage: string,
  accept: (v: T) => boolean = () => true,
): Promise<T> {
  let sub: Sub | undefined;
  let timer: ReturnType<typeof setTimeout> | undefined;
  const event = new Promise<T>((resolve, reject) => {
    timer = setTimeout(() => reject(new Error(timeoutMessage)), ms);
    sub = subscribe((v) => {
      if (accept(v)) resolve(v);
    });
  });
  return Promise.race([event, failed]).finally(() => {
    clearTimeout(timer);
    sub?.remove();
  });
}

let session: Promise<string> | null = null;
let sessionIdOf = '';

/** After a stream error the device session can be left unusable: stop it so the next window opens a fresh one. */
/**
 * The SDK's hingesClosed error only fires on a live stream. Folded glasses usually
 * fail earlier (no session, or a timeout), so read the hinge from the device list.
 */
async function foldedMessage(d: DatNative): Promise<string | null> {
  try {
    const devices = await d.getDevices();
    return devices.some((x) => /closed/i.test(x.hingeState ?? '')) ? STREAM_ERRORS.hingesClosed : null;
  } catch {
    return null;
  }
}

async function dropSession(d: DatNative, id: string) {
  session = null;
  if (id) await d.stopSession(id).catch(() => {});
}

type Shot = { uri: string; at: number; small: Promise<string> };

export function createGlassesSource(
  dat: DatNative | null = getDat(),
  now: () => number = Date.now,
  resize: (uri: string, width: number, height: number) => Promise<string> = downsize,
  resolution: GlassesResolution = 'low',
): FrameSource {
  let running = false;
  let loop: Promise<Shot[]> = Promise.resolve([]);
  let shots: Shot[] = [];
  let streamError: string | null = null;
  let errorSub: Sub | null = null;
  let failed: Promise<never> = new Promise<never>(() => {});
  let sessionId = '';

  let endWindow: () => void = () => {};
  let streamOn = false;
  let frameSub: Sub | null = null;

  type Exporter = DatNative & Required<Pick<DatNative, 'setFrameExport'>>;
  const canExport = (d: DatNative): d is Exporter => typeof d.setFrameExport === 'function';

  /**
   * Stream frames (patched wrapper): turns export on and resolves at the first
   * frame. `streaming` arrives well before frames flow (~1.4 s on HSTN), so the
   * window must open here, not at `streaming`, or it loses half its length.
   */
  async function openExport(d: Exporter, onFile: (uri: string) => void): Promise<void> {
    frameSub = d.addListener('onVideoFrame', (f) => {
      if (!f.filePath) return;
      onFile(f.filePath.startsWith('file://') ? f.filePath : `file://${f.filePath}`); // already <= 1280 px, q0.7
    });
    const first = nextEvent<{ filePath?: string }>(
      (fn) => d.addListener('onVideoFrame', fn),
      failed,
      FIRST_FRAME_TIMEOUT_MS,
      'The glasses camera started but sent no frames.',
      (f) => !!f.filePath,
    );
    first.catch(() => {}); // awaited below
    await d.setFrameExport(true);
    await first;
  }

  async function closeExport(d: DatNative) {
    await d.setFrameExport?.(false).catch(() => {});
    frameSub?.remove();
    frameSub = null;
  }

  /** Collects exported frames until stop() or a stream error. */
  async function collect(d: Exporter): Promise<Shot[]> {
    const ended = new Promise<void>((r) => (endWindow = r));
    try {
      await Promise.race([ended, failed]);
    } finally {
      await closeExport(d);
    }
    return shots;
  }

  /** Fallback for builds without the patch: one capturePhoto round trip per frame (~1 fps on HSTN). */
  async function grab(d: DatNative): Promise<Shot[]> {
    while (running && !streamError) {
      const photo = nextEvent<Photo>(
        (fn) => d.addListener('onPhotoCaptured', fn),
        failed,
        PHOTO_TIMEOUT_MS,
        'The glasses took too long to return a photo.',
      );
      photo.catch(() => {}); // awaited below
      await d.capturePhoto('jpeg');
      const p = await photo;
      const uri = p.filePath.startsWith('file://') ? p.filePath : `file://${p.filePath}`;
      const small = resize(uri, p.width ?? 0, p.height ?? 0);
      small.catch(() => {}); // awaited in stop()
      shots.push({ uri, at: now(), small });
    }
    if (streamError) throw new Error(streamError);
    return shots;
  }

  /** Opens (or reuses) the device session, attaches the camera and waits for `streaming`. */
  async function attach(d: DatNative): Promise<void> {
    streamError = null;
    failed = new Promise<never>((_, reject) => {
      errorSub = d.addListener('onStreamError', (e) => {
        streamError = STREAM_ERRORS[e.type] ?? `The glasses stream failed (${e.type}).`;
        reject(new Error(streamError));
      });
    });
    failed.catch(() => {}); // observed through nextEvent and streamError
    session ??= (async () => {
      await d.configure();
      // Name the connected glasses: the SDK's auto selector reported
      // "no eligible device" on HSTN while getDevices() listed them as connected.
      const device = (await d.getDevices()).find((x) => x.linkState === 'connected');
      const id = await d.createSession(device?.identifier);
      // startSession() returns before the session is up; adding the camera
      // earlier fails with "camera capability unavailable for session".
      const started = nextEvent<{ sessionId: string; state: string }>(
        (fn) => d.addListener('onDeviceSessionStateChange', fn),
        failed,
        SESSION_START_TIMEOUT_MS,
        'The glasses session did not start. Check the glasses are on and connected.',
        (s) => s.sessionId === id && s.state === 'started',
      );
      started.catch(() => {}); // awaited below
      await d.startSession(id);
      await started;
      // If the glasses end the session themselves, open a new one next window.
      const ended = d.addListener('onDeviceSessionStateChange', (s) => {
        if (s.sessionId === id && s.state === 'stopped') {
          ended.remove();
          if (sessionIdOf === id) session = null;
        }
      });
      sessionIdOf = id;
      return id;
    })().catch((e: unknown) => {
      session = null; // let the next window retry
      throw e;
    });
    sessionId = await session;
    const streaming = nextEvent<{ sessionId: string; state: string }>(
      (fn) => d.addListener('onStreamStateChange', fn),
      failed,
      STREAM_START_TIMEOUT_MS,
      'The glasses camera did not start. Check the glasses are on and connected.',
      (s) => s.sessionId === sessionId && s.state === 'streaming',
    );
    streaming.catch(() => {}); // awaited below; may reject while addCameraToSession is pending
    await d.addCameraToSession(sessionId, { resolution, frameRate: 15 });
    await streaming;
  }

  return {
    kind: 'glasses',
    async start() {
      if (!dat) throw new Error(NOT_IN_BUILD);
      const d = dat;
      const folded = await foldedMessage(d);
      if (folded) throw new Error(folded);
      const exporter = canExport(d) ? d : null;
      shots = [];
      try {
        await attach(d);
        running = true;
        if (exporter) {
          await openExport(exporter, (uri) => {
            if (running) shots.push({ uri, at: now(), small: Promise.resolve(uri) });
          });
        }
      } catch (e) {
        running = false;
        await closeExport(d);
        deleteFiles(shots.map((s) => s.uri));
        errorSub?.remove();
        await d.removeCameraFromSession(sessionId).catch(() => {});
        await dropSession(d, sessionId);
        throw new Error(streamError ?? (await foldedMessage(d)) ?? (e instanceof Error ? e.message : String(e)));
      }
      loop = exporter ? collect(exporter) : grab(d);
      loop.catch(() => {}); // surfaced by stop()
    },
    async stop(): Promise<Capture> {
      running = false;
      endWindow();
      let failedWindow = false;
      try {
        await loop;
      } catch (e) {
        failedWindow = true;
        deleteFiles(shots.map((s) => s.uri));
        throw e;
      } finally {
        errorSub?.remove();
        await dat?.removeCameraFromSession(sessionId).catch(() => {});
        if (failedWindow && dat) await dropSession(dat, sessionId);
      }
      const t0 = shots[0]?.at ?? 0;
      const smalls = await Promise.all(shots.map((s) => s.small));
      const frames = shots.map((s, i) => ({ uri: smalls[i], t_ms: s.at - t0 }));
      const span = frames.length > 1 ? frames[frames.length - 1].t_ms / 1000 : 0;
      const fps = span > 0 ? (frames.length - 1) / span : 1;
      const taken = shots.map((s) => s.uri);
      return {
        frames,
        fps: Math.round(Math.min(60, Math.max(0.1, fps)) * 10) / 10,
        cleanup: async () => deleteFiles([...taken, ...smalls]),
      };
    },
    /**
     * Always-on listening: the camera (and capture LED) stays attached and export
     * stays on until stopStream(). Each exported JPEG goes straight to `onFrame`;
     * the caller deletes it with releaseFrames() after upload. Needs the patched
     * wrapper: the ~1 fps photo fallback is too slow to segment signs.
     */
    async startStream(onFrame: (frame: Frame) => void, onError: (e: Error) => void): Promise<StreamInfo> {
      if (!dat) throw new Error(NOT_IN_BUILD);
      const d = dat;
      if (!canExport(d)) throw new Error(NO_STREAM_EXPORT);
      const folded = await foldedMessage(d);
      if (folded) throw new Error(folded);
      let t0: number | undefined;
      try {
        await attach(d);
        streamOn = true;
        await openExport(d, (uri) => {
          if (!streamOn) return;
          const at = now();
          t0 ??= at;
          onFrame({ uri, t_ms: at - t0 });
        });
      } catch (e) {
        streamOn = false;
        await closeExport(d);
        errorSub?.remove();
        await d.removeCameraFromSession(sessionId).catch(() => {});
        await dropSession(d, sessionId);
        throw new Error(streamError ?? (await foldedMessage(d)) ?? (e instanceof Error ? e.message : String(e)));
      }
      failed.catch((e: Error) => {
        if (!streamOn) return;
        streamOn = false;
        onError(e);
      });
      return { fps: 15 };
    },
    async stopStream() {
      if (!dat) return;
      streamOn = false;
      await closeExport(dat);
      errorSub?.remove();
      await dat.removeCameraFromSession(sessionId).catch(() => {});
      if (streamError) await dropSession(dat, sessionId);
    },
    releaseFrames(frames: Frame[]) {
      deleteFiles(frames.map((f) => f.uri));
    },
  };
}
