import type { FrameSourceKind } from '../api/client';

export type { FrameSourceKind };

/** One JPEG frame; `uri` is a local file (native) or a fetchable URL (web). */
export type Frame = { uri: string; t_ms: number };

export type Capture = {
  frames: Frame[];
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
export interface FrameSource {
  kind: FrameSourceKind;
  start(): Promise<void>;
  stop(): Promise<Capture>;
}

export const SOURCE_LABELS: Record<FrameSourceKind, string> = {
  glasses: 'Glasses camera',
  phone_camera: 'Phone camera',
  mock: 'Sample frames',
};

export const TARGET_FPS = 15;
export const MAX_LONG_SIDE = 640;
export const JPEG_QUALITY = 0.7;
