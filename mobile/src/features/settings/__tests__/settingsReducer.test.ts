import { DEFAULT_SETTINGS } from '../settings';
import { initialSettingsState, type SettingsEffect, type SettingsEvent, settingsReducer, type SettingsState } from '../settingsReducer';

function play(events: SettingsEvent[], state = initialSettingsState(DEFAULT_SETTINGS, ['mock', 'phone_camera'])) {
  const effects: SettingsEffect[] = [];
  for (const event of events) {
    const [next, out] = settingsReducer(state, event);
    state = next;
    effects.push(...out);
  }
  return { state, effects } satisfies { state: SettingsState; effects: SettingsEffect[] };
}

describe('settings screen', () => {
  it('saves the edited fields with a normalized address and a trimmed key', () => {
    const { effects } = play([
      { type: 'server-url-edited', value: ' 192.168.1.20:8001/ ' },
      { type: 'api-key-edited', value: ' k ' },
      { type: 'window-picked', value: 5500 },
      { type: 'transport-picked', value: 'websocket' },
      { type: 'classifier-picked', value: 'phone_int8' },
      { type: 'threshold-picked', value: 0.8 },
      { type: 'save-pressed' },
    ]);

    expect(effects).toEqual([
      {
        type: 'save-settings',
        draft: { ...initialSettingsState(DEFAULT_SETTINGS, ['mock']).draft, serverUrl: 'http://192.168.1.20:8001', apiKey: 'k', windowMs: 5500, transport: 'websocket', classifier: 'phone_int8', confidenceThreshold: 0.8 },
      },
    ]);
  });

  it('shows the address error and saves nothing for a bad address, then saves once it is fixed', () => {
    const bad = play([{ type: 'server-url-edited', value: 'not a url' }, { type: 'save-pressed' }]);
    expect(bad.state.urlError).toContain('Enter a full address');
    expect(bad.effects).toEqual([]);

    const fixed = play([{ type: 'server-url-edited', value: '10.0.0.2:8001' }, { type: 'save-pressed' }], bad.state);
    expect(fixed.state.urlError).toBeNull();
    expect(fixed.effects.map((e) => e.type)).toEqual(['save-settings']);
  });

  it('runs one connection test at a time and ignores the answer to an earlier test', () => {
    const { state, effects } = play([
      { type: 'check-pressed' },
      { type: 'check-pressed' },
      { type: 'check-finished', id: 99, result: { ok: true, text: 'stale' } },
    ]);
    expect(effects).toEqual([{ type: 'test-connection', id: 1, serverUrl: DEFAULT_SETTINGS.serverUrl, apiKey: '' }]);
    expect(state.check).toEqual({ status: 'checking', id: 1 });

    const done = play([{ type: 'check-finished', id: 1, result: { ok: false, text: 'down' } }], state);
    expect(done.state.check).toEqual({ status: 'done', result: { ok: false, text: 'down' } });
  });

  it('starts on an available source when the saved one is not available', () => {
    const state = initialSettingsState({ ...DEFAULT_SETTINGS, source: 'glasses' }, ['phone_camera', 'mock']);

    expect(state.draft.source).toBe('phone_camera');
  });

  it('counts saved telemetry when opened, and exports it once even if Export is pressed twice', () => {
    const { state, effects } = play([
      { type: 'screen-opened' },
      { type: 'telemetry-counted', count: 12 },
      { type: 'export-telemetry-pressed' },
      { type: 'export-telemetry-pressed' },
      { type: 'telemetry-exported' },
    ]);

    expect(effects).toEqual([{ type: 'count-telemetry' }, { type: 'export-telemetry' }]);
    expect(state.telemetry).toEqual({ status: 'ready', count: 12 });
  });

  it('clears saved telemetry only after a confirm', () => {
    const { state, effects } = play([
      { type: 'screen-opened' },
      { type: 'telemetry-counted', count: 3 },
      { type: 'clear-telemetry-pressed' },
      { type: 'clear-telemetry-cancelled' },
      { type: 'clear-telemetry-pressed' },
      { type: 'clear-telemetry-confirmed' },
      { type: 'telemetry-cleared' },
    ]);

    expect(effects).toEqual([{ type: 'count-telemetry' }, { type: 'clear-telemetry' }]);
    expect(state.telemetry).toEqual({ status: 'ready', count: 0, note: 'Saved telemetry cleared.' });
  });

  it('with nothing saved, Export and Clear do nothing', () => {
    const { state, effects } = play([
      { type: 'screen-opened' },
      { type: 'telemetry-counted', count: 0 },
      { type: 'export-telemetry-pressed' },
      { type: 'clear-telemetry-pressed' },
    ]);

    expect(effects).toEqual([{ type: 'count-telemetry' }]);
    expect(state.telemetry).toEqual({ status: 'ready', count: 0 });
  });

  it('a failed export keeps the records and says why', () => {
    const { state } = play([
      { type: 'screen-opened' },
      { type: 'telemetry-counted', count: 5 },
      { type: 'export-telemetry-pressed' },
      { type: 'telemetry-failed', message: 'Could not export the telemetry.' },
    ]);

    expect(state.telemetry).toEqual({ status: 'ready', count: 5, note: 'Could not export the telemetry.' });
  });
});
