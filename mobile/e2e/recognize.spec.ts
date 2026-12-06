import { expect, type Page, test } from '@playwright/test';

import { isChunk, isWindowFinish } from './helpers';

// Record what the app asks the browser to speak, and fire onstart so the app
// can timestamp tts_start (headless Chromium has no voices).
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

test.beforeEach(async ({ page }) => {
  await stubSpeech(page);
  await page.goto('/');
});

test('shows the server health indicator', async ({ page }) => {
  await expect(page.getByTestId('health-status')).toContainText('Server ready');
});

test('mock recognize flow shows top guesses, status, and speaks speak_text', async ({ page }) => {
  await expect(page.getByTestId('source-label')).toContainText('Sample frames');

  const recognizeRequest = page.waitForRequest((r) => isWindowFinish(r.url()));
  const chunk = page.waitForRequest((r) => isChunk(r.url()));
  const telemetryResponse = page.waitForResponse((r) => r.url().endsWith('/v1/telemetry/latency'));

  await page.getByTestId('listen-button').click();
  await expect(page.getByTestId('recognizing')).toBeVisible();
  await expect(page.getByTestId('listen-button')).toHaveText('Finish now');
  await chunk; // frames go out while the window is open
  await page.getByTestId('listen-button').click(); // end the window early

  const request = await recognizeRequest;
  expect(request.headers()['content-type']).toContain('multipart/form-data');

  await expect(page.getByTestId('result-status')).toHaveText('Recognized');
  await expect(page.getByTestId('result-lead')).toContainText('confident');
  const speakText = page.getByTestId('speak-text');
  await expect(speakText).toHaveText('thank you');
  await expect(page.getByTestId('prediction-0')).toBeVisible();

  await expect.poll(() => page.evaluate(() => (window as unknown as { __spoken: string[] }).__spoken)).toEqual([
    'thank you',
  ]);

  const telemetry = await telemetryResponse;
  expect(telemetry.status()).toBe(204); // Prism validated the LatencyReport body against the contract
  const report = telemetry.request().postDataJSON();
  expect(report).toMatchObject({ source: 'mock', frame_count: expect.any(Number) });
  expect(report.tts_start_ms_epoch).toBeGreaterThanOrEqual(report.response_received_ms_epoch);
});

test('the window closes on its own after 2.5 s', async ({ page }) => {
  await page.getByTestId('listen-button').click();
  await expect(page.getByTestId('recognizing')).toBeVisible();
  await expect(page.getByTestId('result-status')).toHaveText('Recognized', { timeout: 10_000 });
});

test('changing the server URL in settings is used for health checks', async ({ page }) => {
  await expect(page.getByTestId('health-status')).toContainText('Server ready');

  await page.getByTestId('settings-button').click();
  const url = page.getByTestId('server-url-input');
  await url.fill('not a url');
  await page.getByTestId('save-settings').click();
  await expect(page.getByTestId('server-url-hint')).toContainText('Enter a full address');

  await url.fill('http://localhost:4999');
  await page.getByTestId('save-settings').click();
  await expect(page.getByTestId('health-status')).toContainText("Can't reach server");

  // The setting persists across reloads.
  await page.reload();
  await expect(page.getByTestId('health-status')).toContainText("Can't reach server");

  await page.getByTestId('settings-button').click();
  await expect(page.getByTestId('server-url-input')).toHaveValue('http://localhost:4999');
  await page.getByTestId('server-url-input').fill('http://localhost:4010');
  await page.getByTestId('save-settings').click();
  await expect(page.getByTestId('health-status')).toContainText('Server ready');
});
