import { expect, type Page, test } from '@playwright/test';

import { REAL } from '../playwright.real.config';

// The app against the real FastAPI server (see playwright.real.config.ts).
const FALLBACK = "Sorry, I didn't catch that.";

async function stubSpeech(page: Page) {
  await page.addInitScript(() => {
    const spoken: string[] = [];
    (window as unknown as { __spoken: string[] }).__spoken = spoken;
    window.speechSynthesis.speak = (u: SpeechSynthesisUtterance) => {
      spoken.push(u.text);
      setTimeout(() => u.onstart?.(new Event('start') as SpeechSynthesisEvent), 10);
    };
  });
}

/** Seeds the stored settings (AsyncStorage is localStorage on web) before the app boots. */
async function openWith(page: Page, settings: { serverUrl: string; apiKey?: string; mockSet?: 'hands' | 'dark' }) {
  await stubSpeech(page);
  await page.addInitScript((s) => {
    window.localStorage.setItem(
      'glasssign.settings.v1',
      JSON.stringify({ apiKey: '', source: 'mock', mockSet: 'hands', ...s }),
    );
  }, settings);
  await page.goto('/');
}

const spoken = (page: Page) => page.evaluate(() => (window as unknown as { __spoken: string[] }).__spoken);

/** Taps Listen, ends the window early, and returns the server's JSON answer. */
async function recognizeOnce(page: Page) {
  const response = page.waitForResponse((r) => /\/v1\/sessions\/[^/]+\/recognize$/.test(r.url()));
  const chunk = page.waitForRequest((r) => /\/v1\/sessions\/[^/]+\/frames$/.test(r.url()));
  await page.getByTestId('listen-button').click();
  await expect(page.getByTestId('recognizing')).toBeVisible();
  await chunk;
  await page.getByTestId('listen-button').click();
  const r = await response;
  return { status: r.status(), body: await r.json() };
}

test('recognized: shows the top guesses, speaks speak_text, and the server accepts telemetry', async ({ page }) => {
  await openWith(page, { serverUrl: REAL.confident });
  await expect(page.getByTestId('health-status')).toContainText('Server ready');

  const telemetry = page.waitForResponse((r) => r.url().endsWith('/v1/telemetry/latency'));
  const { status, body } = await recognizeOnce(page);
  expect(status).toBe(200);
  expect(body).toMatchObject({ status: 'recognized', model_id: 'e2e-always-confident' });

  await expect(page.getByTestId('result-status')).toHaveText('Recognized');
  await expect(page.getByTestId('speak-text')).toHaveText(body.speak_text);
  expect(body.speak_text).toBe(body.predictions[0].english);
  await expect(page.getByTestId('prediction-0')).toContainText(body.predictions[0].english);
  await expect.poll(() => spoken(page)).toEqual([body.speak_text]);

  const t = await telemetry;
  expect(t.status()).toBe(204);
  const report = t.request().postDataJSON();
  expect(report).toMatchObject({ request_id: body.request_id, client_request_id: body.client_request_id, source: 'mock' });
  expect(report.tts_start_ms_epoch).toBeGreaterThanOrEqual(report.response_received_ms_epoch);

  // The debug line shows this request's end-to-end and server timings.
  await expect(page.getByTestId('latency-line')).toContainText('server');
});

test('low_confidence: the fallback phrase is shown and spoken, not a guess', async ({ page }) => {
  await openWith(page, { serverUrl: REAL.unsure });
  await expect(page.getByTestId('health-status')).toContainText('Server ready');

  const { body } = await recognizeOnce(page);
  expect(body.status).toBe('low_confidence');

  await expect(page.getByTestId('result-status')).toHaveText('Low confidence');
  await expect(page.getByTestId('speak-text')).toHaveText(FALLBACK);
  await expect.poll(() => spoken(page)).toEqual([FALLBACK]);
});

test('no_hands: a covered lens gets the fallback phrase', async ({ page }) => {
  await openWith(page, { serverUrl: REAL.confident, mockSet: 'dark' });
  await expect(page.getByTestId('health-status')).toContainText('Server ready');

  const { body } = await recognizeOnce(page);
  expect(body).toMatchObject({ status: 'no_hands', predictions: [] });

  await expect(page.getByTestId('result-status')).toHaveText('No hands seen');
  await expect(page.getByTestId('speak-text')).toHaveText(FALLBACK);
  await expect.poll(() => spoken(page)).toEqual([FALLBACK]);
});

test('401: a server with ASL_API_KEY asks for the key, and works once it is entered', async ({ page }) => {
  await openWith(page, { serverUrl: REAL.keyed });
  await expect(page.getByTestId('health-status')).toContainText('Check API key in Settings');

  // The window session is refused as the window opens, before the wearer signs.
  const refused = page.waitForResponse((r) => r.url().endsWith('/v1/sessions'));
  await page.getByTestId('listen-button').click();
  expect((await refused).status()).toBe(401);
  await expect(page.getByTestId('error-text')).toContainText('Check the API key in Settings');
  expect(await spoken(page)).toEqual([]);

  await page.getByTestId('settings-button').click();
  await page.getByTestId('api-key-input').fill(REAL.apiKey);
  await page.getByTestId('save-settings').click();
  await expect(page.getByTestId('health-status')).toContainText('Server ready');

  const again = await recognizeOnce(page);
  expect(again.status).toBe(200);
  await expect(page.getByTestId('result-status')).toBeVisible();
});

test('test connection reports the model on the server', async ({ page }) => {
  await openWith(page, { serverUrl: 'http://localhost:4999' });
  await page.getByTestId('settings-button').click();
  await page.getByTestId('test-connection').click();
  await expect(page.getByTestId('connection-result')).toContainText("Can't reach");

  await page.getByTestId('server-url-input').fill(REAL.confident);
  await page.getByTestId('test-connection').click();
  await expect(page.getByTestId('connection-result')).toContainText('e2e-always-confident');
});
