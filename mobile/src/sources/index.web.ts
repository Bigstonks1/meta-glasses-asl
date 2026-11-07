// Web build (Playwright e2e, design checks): only the mock source; native camera
// and glasses modules are never imported here.
import { createMockSource } from './mock';
import type { FrameSource, FrameSourceKind } from './types';

export const AVAILABLE_SOURCES: FrameSourceKind[] = ['mock'];

export function createSource(_kind: FrameSourceKind, _getCamera: () => unknown): FrameSource {
  return createMockSource();
}
