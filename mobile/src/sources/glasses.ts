import { requireOptionalNativeModule } from 'expo';

import { deleteFiles, downsize } from './phoneCamera';
import type { Capture, FrameSource } from './types';

/**
 * Oakley Meta HSTN frames through `@chrisgocode/expo-meta-wearables-dat` (v2.2,
 * Meta Wearables DAT SDK 1.0). We talk to its native module ("EMWDAT") directly
 * via requireOptionalNativeModule, so this file bundles and fails with a clear
 * message when the package isn't installed (the Android, web and Jest builds).
 *
 * The wrapper never hands stream frames to JS: `onVideoFrame` carries only
 * { timestamp, width, height }; the pixels go straight to its native view. What
 * JS can get is one JPEG file per `capturePhoto()` (`onPhotoCaptured`), so a
 * window is a loop of photo captures from the live stream. The rate on real
 * glasses is unknown until the spike (docs/glasses-spike.md); t_ms and fps are
 * measured, as for the phone camera.
 *
 * The device session stays open between windows. The camera (and the glasses'
 * capture LED) is attached only for the window: start() attaches it and waits
 * for `streaming`, stop() detaches it.
 */

type Sub = { remove(): void };
type Photo = { filePath: string; width?: number; height?: number };
type Device = { identifier: string; name: string; linkState: string; deviceType: string };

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
  addCameraToSession(
    sessionId: string,
    config: { resolution: 'low' | 'medium' | 'high'; frameRate: number },
  ): Promise<void>;
  removeCameraFromSession(sessionId: string): Promise<void>;
  capturePhoto(format: 'jpeg'): Promise<unknown>;
  addListener(event: 'onPhotoCaptured', fn: (p: Photo) => void): Sub;
  addListener(event: 'onStreamStateChange', fn: (p: { sessionId: string; state: string }) => void): Sub;
  addListener(event: 'onStreamError', fn: (p: { type: string }) => void): Sub;
};

export const NOT_IN_BUILD = 'The glasses camera is not part of this build. Switch to the phone camera in Settings.';

const STREAM_START_TIMEOUT_MS = 10_000;
const PHOTO_TIMEOUT_MS = 3_000;

const STREAM_ERRORS: Record<string, string> = {
  deviceNotFound: 'No glasses found. Open the Meta AI app and check they are paired.',
  deviceNotConnected: 'The glasses are not connected. Unfold them and put them on.',
  permissionDenied: 'Camera access on the glasses was denied. Use Connect glasses in Settings.',
  hingesClosed: 'The glasses are folded. Unfold them to use the camera.',
  thermalCritical: 'The glasses are too hot to stream. Let them cool down.',
  timeout: 'The glasses camera did not respond in time.',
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
    return device
      ? { ready: true, text: `Ready: ${device.name}.` }
      : { ready: false, text: 'Registered, but no glasses are connected right now.' };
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

type Shot = { uri: string; at: number; small: Promise<string> };

export function createGlassesSource(
  dat: DatNative | null = getDat(),
  now: () => number = Date.now,
  resize: (uri: string, width: number, height: number) => Promise<string> = downsize,
): FrameSource {
  let running = false;
  let loop: Promise<Shot[]> = Promise.resolve([]);
  let shots: Shot[] = [];
  let streamError: string | null = null;
  let errorSub: Sub | null = null;
  let failed: Promise<never> = new Promise<never>(() => {});
  let sessionId = '';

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

  return {
    kind: 'glasses',
    async start() {
      if (!dat) throw new Error(NOT_IN_BUILD);
      const d = dat;
      streamError = null;
      shots = [];
      failed = new Promise<never>((_, reject) => {
        errorSub = d.addListener('onStreamError', (e) => {
          streamError = STREAM_ERRORS[e.type] ?? `The glasses stream failed (${e.type}).`;
          reject(new Error(streamError));
        });
      });
      failed.catch(() => {}); // observed through nextEvent and streamError
      try {
        session ??= (async () => {
          await d.configure();
          const id = await d.createSession();
          await d.startSession(id);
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
        await d.addCameraToSession(sessionId, { resolution: 'low', frameRate: 15 });
        await streaming;
      } catch (e) {
        errorSub?.remove();
        await d.removeCameraFromSession(sessionId).catch(() => {});
        throw new Error(streamError ?? (e instanceof Error ? e.message : String(e)));
      }
      running = true;
      loop = grab(d);
      loop.catch(() => {}); // surfaced by stop()
    },
    async stop(): Promise<Capture> {
      running = false;
      try {
        await loop;
      } catch (e) {
        deleteFiles(shots.map((s) => s.uri));
        throw e;
      } finally {
        errorSub?.remove();
        await dat?.removeCameraFromSession(sessionId).catch(() => {});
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
  };
}
