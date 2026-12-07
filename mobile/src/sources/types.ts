import type { FrameSourceKind } from '../api/client';

export type { FrameSourceKind };

/** One JPEG frame; `uri` is a local file (native) or a fetchable URL (web). */
export type Frame = { uri: string; t_ms: number };

export type Capture<F extends Frame = Frame> = {
  frames: F[];
  fps: number;
  /** Width and height of the stream before downsampling, if known. */
  sourceResolution?: [number, number];
  /** Deletes any temporary files the source wrote. Called after upload. */
  cleanup?: () => Promise<void>;
};

/**
 * Every input goes through this interface (AGENTS.md). A capture window is
 * start() ... stop(); stop() returns the frames in temporal order, already
 * downsampled per the contract guidance (<= 640 px long side, JPEG q~70).
 */
export interface FrameSource<F extends Frame = Frame> {
  kind: FrameSourceKind;
  start(): Promise<void>;
  stop(): Promise<Capture<F>>;
  /**
   * Always-on listening (FR12): keeps capturing until stopStream(), handing each
   * frame to `onFrame` as it arrives, in order, with `t_ms` on the session clock
   * (ms since the stream's first frame). `onError` fires once if the camera fails
   * mid-stream. Resolves once frames are flowing.
   */
  startStream(onFrame: (frame: F) => void, onError: (e: Error) => void): Promise<StreamInfo>;
  /** Stops capturing. Frames already handed out stay valid until released. */
  stopStream(): Promise<void>;
  /** Deletes the temporary files of frames handed out by the stream (after upload, or when dropped). */
  releaseFrames(frames: F[]): void;
}

export type StreamInfo = {
  /** Nominal frame rate, for the session request. */
  fps: number;
  sourceResolution?: [number, number];
};

export const SOURCE_LABELS: Record<FrameSourceKind, string> = {
  glasses: 'Glasses camera',
  phone_camera: 'Phone camera',
  mock: 'Sample frames',
};

/**
 * Glasses camera stream presets (Meta DAT: low 360x640, medium 504x896, high 720x1280). Over
 * Bluetooth, higher presets cost frame rate (glasses-spike.md: low 14.2 fps, medium 6.4 fps);
 * Wi-Fi streaming needs the Hotspot Configuration entitlement.
 */
export type GlassesResolution = 'low' | 'medium' | 'high';

export const GLASSES_RESOLUTIONS: Record<GlassesResolution, { label: string; size: string }> = {
  low: { label: 'Low', size: '360×640' },
  medium: { label: 'Medium', size: '504×896' },
  high: { label: 'High', size: '720×1280' },
};

export const TARGET_FPS = 15;
export const MAX_LONG_SIDE = 640;
export const JPEG_QUALITY = 0.7;
