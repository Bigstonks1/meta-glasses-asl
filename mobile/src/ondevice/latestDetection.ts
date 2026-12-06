import { useSyncExternalStore } from 'react';

import type { DebugCompareResult, LandmarkFrame } from '../api/client';

function createStore<T>(initial: T) {
  let value = initial;
  const listeners = new Set<() => void>();
  return {
    get: () => value,
    set(next: T) {
      value = next;
      listeners.forEach((l) => l());
    },
    subscribe(listener: () => void) {
      listeners.add(listener);
      return () => {
        listeners.delete(listener);
      };
    },
  };
}

type Store<T> = ReturnType<typeof createStore<T>>;

function useStore<T>(store: Store<T>): T {
  return useSyncExternalStore(store.subscribe, store.get, store.get);
}

/** The newest device landmarks, for the on-phone overlay. Null before the first frame. */
export type Latest = { frame: LandmarkFrame | null; size: [number, number] } | null;

export const latestDetection = createStore<Latest>(null);
export const useLatestDetection = () => useStore(latestDetection);

/** The last /v1/debug/compare answer, for the debug line on the Recognize screen. */
export const lastComparison = createStore<DebugCompareResult | null>(null);
export const useLastComparison = () => useStore(lastComparison);
