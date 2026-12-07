import { fakeServer } from '../../../test/fakeServer';
import AsyncStorage from '@react-native-async-storage/async-storage';

import { DEFAULT_SETTINGS, loadSettings, normalizeServerUrl, phoneModel, saveSettings, validateServerUrl } from '../settings';
import { testConnection } from '../testConnection';

describe('server address', () => {
  it('accepts a bare LAN address and adds http://', () => {
    expect(normalizeServerUrl(' 192.168.1.20:8001/ ')).toBe('http://192.168.1.20:8001');
    expect(validateServerUrl('192.168.1.20:8001')).toBeNull();
    expect(normalizeServerUrl('https://abc.trycloudflare.com')).toBe('https://abc.trycloudflare.com');
    expect(validateServerUrl('https://abc.trycloudflare.com')).toBeNull();
  });

  it('rejects things that are not an address', () => {
    for (const bad of ['', 'not a url', 'http://', '192.168.1.20:99999', 'ftp://host']) {
      expect(validateServerUrl(bad)).toContain('Enter a full address');
    }
  });
});

describe('capture window', () => {
  it('defaults to 2.5 s for settings saved before the option existed, and keeps a saved choice', async () => {
    await AsyncStorage.setItem('glasssign.settings.v1', JSON.stringify({ serverUrl: 'http://192.168.0.15:8001' }));
    const old = await loadSettings();
    expect(old.windowMs).toBe(2500);
    await saveSettings({ ...old, windowMs: 5500 });
    expect((await loadSettings()).windowMs).toBe(5500);
  });
});

describe('stored settings', () => {
  it('replaces each invalid or unknown stored value with its default and keeps the valid ones', async () => {
    await AsyncStorage.setItem(
      'glasssign.settings.v1',
      JSON.stringify({
        serverUrl: 'http://192.168.0.15:8001',
        source: 'webcam',
        windowMs: '5500',
        network: 'hotspot',
        apiKey: 42,
        transport: 'websocket',
        classifier: 'phone_fp16',
        confidenceThreshold: 0.42,
      }),
    );

    const loaded = await loadSettings();

    expect(loaded).toEqual({ ...DEFAULT_SETTINGS, serverUrl: 'http://192.168.0.15:8001', network: 'hotspot', transport: 'websocket' });
    expect(DEFAULT_SETTINGS.classifier).toBe('laptop');
    expect(DEFAULT_SETTINGS.confidenceThreshold).toBeNull();
    expect(DEFAULT_SETTINGS.transport).toBe('http');
  });

  it('falls back to the defaults for a value that is not JSON', async () => {
    await AsyncStorage.setItem('glasssign.settings.v1', '{not json');

    expect(await loadSettings()).toEqual(DEFAULT_SETTINGS);
  });
});

describe('test-set recording', () => {
  it('is never on when the app starts, even if it was saved on', async () => {
    const on = { ...(await loadSettings()), storeLandmarks: true };
    await saveSettings(on);
    expect((await loadSettings()).storeLandmarks).toBe(false);
  });
});

describe('test connection', () => {
  it('reports the loaded model', async () => {
    const server = fakeServer();
    const check = await testConnection('http://10.0.2.2:8001', '', server.fetch);
    expect(check.ok).toBe(true);
    expect(check.text).toMatch(/^Connected in \d+ ms\. Model test-model, 250 signs, threshold 0.55\.$/);
    expect(server.calls.map((c) => c.path)).toEqual(['/v1/health', '/v1/model']);
  });

  it('explains a rejected API key', async () => {
    const check = await testConnection('http://10.0.2.2:8001', 'x', fakeServer({ healthStatus: 401 }).fetch);
    expect(check).toEqual({ ok: false, text: expect.stringContaining('Check the API key in Settings') });
  });

  it('explains an unreachable server', async () => {
    const down = async () => {
      throw new TypeError('Network request failed');
    };
    const check = await testConnection('http://10.0.2.2:8001', '', down);
    expect(check.ok).toBe(false);
    expect(check.text).toContain("Can't reach http://10.0.2.2:8001");
  });
});

describe('recognition on the phone', () => {
  const phone = { ...DEFAULT_SETTINGS, inference: 'device_landmarks' as const };

  it('runs the picked model when the phone computes the landmarks', () => {
    expect(phoneModel({ ...phone, classifier: 'phone_fp32' })).toBe('fp32');
    expect(phoneModel({ ...phone, classifier: 'phone_int8' })).toBe('int8');
    expect(phoneModel({ ...phone, classifier: 'phone_webcam' })).toBe('webcam');
    expect(phoneModel({ ...phone, classifier: 'phone_kaggle' })).toBe('kaggle');
    expect(phoneModel({ ...phone, classifier: 'laptop' })).toBeNull();
  });

  it('keeps a stored threshold choice', async () => {
    await AsyncStorage.setItem('glasssign.settings.v1', JSON.stringify({ classifier: 'phone_kaggle', confidenceThreshold: 0.7 }));

    expect(await loadSettings()).toMatchObject({ classifier: 'phone_kaggle', confidenceThreshold: 0.7 });
  });

  it('leaves the sign to the laptop when the laptop computes landmarks or saves them for the test set', () => {
    expect(phoneModel({ ...DEFAULT_SETTINGS, classifier: 'phone_fp32' })).toBeNull();
    expect(phoneModel({ ...phone, classifier: 'phone_fp32', storeLandmarks: true })).toBeNull();
  });
});
