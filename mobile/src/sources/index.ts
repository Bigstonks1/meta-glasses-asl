import type { CameraView } from 'expo-camera';

import { createGlassesSource } from './glasses';
import { type MockSet, createMockSource } from './mock';
import { createPhoneCameraSource } from './phoneCamera';
import type { FrameSource, FrameSourceKind } from './types';

export const AVAILABLE_SOURCES: FrameSourceKind[] = ['glasses', 'phone_camera', 'mock'];

export function createSource(
  kind: FrameSourceKind,
  getCamera: () => CameraView | null,
  mockSet: MockSet = 'hands',
): FrameSource {
  switch (kind) {
    case 'glasses':
      return createGlassesSource();
    case 'phone_camera':
      return createPhoneCameraSource(getCamera);
    case 'mock':
      return createMockSource({ set: mockSet });
  }
}
