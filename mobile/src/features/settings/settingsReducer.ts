import type { MockSet } from '../../sources/mock';
import type { FrameSourceKind, GlassesResolution } from '../../sources/types';
import { type Classifier, type Inference, normalizeServerUrl, type Settings, type Transport, validateServerUrl } from './settings';
import type { ConnectionCheck } from './testConnection';

/** The fields the screen edits; the rest of Settings is kept as it was. */
export type Draft = Pick<
  Settings,
  | 'serverUrl'
  | 'apiKey'
  | 'source'
  | 'mockSet'
  | 'glassesResolution'
  | 'windowMs'
  | 'storeLandmarks'
  | 'inference'
  | 'landmarkOverlay'
  | 'debugCompare'
  | 'transport'
  | 'classifier'
  | 'confidenceThreshold'
>;

export type CheckState = { status: 'idle' } | { status: 'checking'; id: number } | { status: 'done'; result: ConnectionCheck };

/** Latency telemetry saved on the phone: how many reports, and whether an export or clear is running. */
export type SavedTelemetry =
  | { status: 'counting' }
  | { status: 'ready'; count: number; note?: string }
  | { status: 'confirm-clear'; count: number }
  | { status: 'working'; count: number };

export type SettingsState = {
  draft: Draft;
  urlError: string | null;
  check: CheckState;
  nextCheckId: number;
  telemetry: SavedTelemetry;
};

export type SettingsEvent =
  | { type: 'server-url-edited'; value: string }
  | { type: 'api-key-edited'; value: string }
  | { type: 'source-picked'; value: FrameSourceKind }
  | { type: 'mock-set-picked'; value: MockSet }
  | { type: 'resolution-picked'; value: GlassesResolution }
  | { type: 'window-picked'; value: number }
  | { type: 'recording-picked'; value: boolean }
  | { type: 'inference-picked'; value: Inference }
  | { type: 'overlay-picked'; value: boolean }
  | { type: 'compare-picked'; value: boolean }
  | { type: 'transport-picked'; value: Transport }
  | { type: 'classifier-picked'; value: Classifier }
  | { type: 'threshold-picked'; value: number | null }
  | { type: 'save-pressed' }
  | { type: 'check-pressed' }
  | { type: 'check-finished'; id: number; result: ConnectionCheck }
  | { type: 'screen-opened' }
  | { type: 'telemetry-counted'; count: number }
  | { type: 'export-telemetry-pressed' }
  | { type: 'telemetry-exported' }
  | { type: 'clear-telemetry-pressed' }
  | { type: 'clear-telemetry-cancelled' }
  | { type: 'clear-telemetry-confirmed' }
  | { type: 'telemetry-cleared' }
  | { type: 'telemetry-failed'; message: string };

export type SettingsEffect =
  | { type: 'save-settings'; draft: Draft }
  | { type: 'test-connection'; id: number; serverUrl: string; apiKey: string }
  | { type: 'count-telemetry' }
  | { type: 'export-telemetry' }
  | { type: 'clear-telemetry' };

export function initialSettingsState(initial: Settings, available: readonly FrameSourceKind[]): SettingsState {
  const { serverUrl, apiKey, mockSet, glassesResolution, windowMs, storeLandmarks } = initial;
  const { inference, landmarkOverlay, debugCompare, transport, classifier, confidenceThreshold } = initial;
  const source = available.includes(initial.source) ? initial.source : (available[0] ?? initial.source);
  return {
    draft: {
      serverUrl,
      apiKey,
      source,
      mockSet,
      glassesResolution,
      windowMs,
      storeLandmarks,
      inference,
      landmarkOverlay,
      debugCompare,
      transport,
      classifier,
      confidenceThreshold,
    },
    urlError: null,
    check: { status: 'idle' },
    nextCheckId: 1,
    telemetry: { status: 'counting' },
  };
}

const countOf = (t: SavedTelemetry): number => (t.status === 'counting' ? 0 : t.count);

const edit = (s: SettingsState, patch: Partial<Draft>): [SettingsState, SettingsEffect[]] => [
  { ...s, draft: { ...s.draft, ...patch } },
  [],
];

export function settingsReducer(s: SettingsState, event: SettingsEvent): [SettingsState, SettingsEffect[]] {
  switch (event.type) {
    case 'server-url-edited':
      return edit(s, { serverUrl: event.value });
    case 'api-key-edited':
      return edit(s, { apiKey: event.value });
    case 'source-picked':
      return edit(s, { source: event.value });
    case 'mock-set-picked':
      return edit(s, { mockSet: event.value });
    case 'resolution-picked':
      return edit(s, { glassesResolution: event.value });
    case 'window-picked':
      return edit(s, { windowMs: event.value });
    case 'recording-picked':
      return edit(s, { storeLandmarks: event.value });
    case 'inference-picked':
      return edit(s, { inference: event.value });
    case 'overlay-picked':
      return edit(s, { landmarkOverlay: event.value });
    case 'compare-picked':
      return edit(s, { debugCompare: event.value });
    case 'transport-picked':
      return edit(s, { transport: event.value });
    case 'classifier-picked':
      return edit(s, { classifier: event.value });
    case 'threshold-picked':
      return edit(s, { confidenceThreshold: event.value });
    case 'save-pressed': {
      const urlError = validateServerUrl(s.draft.serverUrl);
      if (urlError) return [{ ...s, urlError }, []];
      const draft = { ...s.draft, serverUrl: normalizeServerUrl(s.draft.serverUrl), apiKey: s.draft.apiKey.trim() };
      return [{ ...s, urlError }, [{ type: 'save-settings', draft }]];
    }
    case 'check-pressed': {
      const urlError = validateServerUrl(s.draft.serverUrl);
      if (urlError) return [{ ...s, urlError }, []];
      if (s.check.status === 'checking') return [s, []];
      const id = s.nextCheckId;
      return [
        { ...s, urlError, check: { status: 'checking', id }, nextCheckId: id + 1 },
        [{ type: 'test-connection', id, serverUrl: normalizeServerUrl(s.draft.serverUrl), apiKey: s.draft.apiKey }],
      ];
    }
    case 'check-finished':
      if (s.check.status !== 'checking' || s.check.id !== event.id) return [s, []];
      return [{ ...s, check: { status: 'done', result: event.result } }, []];
    case 'screen-opened':
      return [{ ...s, telemetry: { status: 'counting' } }, [{ type: 'count-telemetry' }]];
    case 'telemetry-counted':
      return [{ ...s, telemetry: { status: 'ready', count: event.count } }, []];
    case 'export-telemetry-pressed':
      if (s.telemetry.status !== 'ready' || s.telemetry.count === 0) return [s, []];
      return [{ ...s, telemetry: { status: 'working', count: s.telemetry.count } }, [{ type: 'export-telemetry' }]];
    case 'telemetry-exported':
      return [{ ...s, telemetry: { status: 'ready', count: countOf(s.telemetry) } }, []];
    case 'clear-telemetry-pressed':
      if (s.telemetry.status !== 'ready' || s.telemetry.count === 0) return [s, []];
      return [{ ...s, telemetry: { status: 'confirm-clear', count: s.telemetry.count } }, []];
    case 'clear-telemetry-cancelled':
      if (s.telemetry.status !== 'confirm-clear') return [s, []];
      return [{ ...s, telemetry: { status: 'ready', count: s.telemetry.count } }, []];
    case 'clear-telemetry-confirmed':
      if (s.telemetry.status !== 'confirm-clear') return [s, []];
      return [{ ...s, telemetry: { status: 'working', count: s.telemetry.count } }, [{ type: 'clear-telemetry' }]];
    case 'telemetry-cleared':
      return [{ ...s, telemetry: { status: 'ready', count: 0, note: 'Saved telemetry cleared.' } }, []];
    case 'telemetry-failed':
      return [{ ...s, telemetry: { status: 'ready', count: countOf(s.telemetry), note: event.message } }, []];
    default: {
      const unhandled: never = event;
      return [s, unhandled];
    }
  }
}
