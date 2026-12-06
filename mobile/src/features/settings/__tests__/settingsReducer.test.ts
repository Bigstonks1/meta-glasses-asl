import { DEFAULT_SETTINGS } from '../settings';
import { initialSettingsState, type SettingsEffect, type SettingsEvent, settingsReducer, type SettingsState } from '../settingsReducer';

jest.mock('@react-native-async-storage/async-storage', () =>
  jest.requireActual('@react-native-async-storage/async-storage/jest/async-storage-mock'),
);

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
      { type: 'save-pressed' },
    ]);

    expect(effects).toEqual([
      {
        type: 'save-settings',
        draft: { ...initialSettingsState(DEFAULT_SETTINGS, ['mock']).draft, serverUrl: 'http://192.168.1.20:8001', apiKey: 'k', windowMs: 5500, transport: 'websocket', classifier: 'phone_int8' },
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
});
