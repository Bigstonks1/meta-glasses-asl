import { expect, test } from '@playwright/test';

import { openWith, spoken } from './helpers';

// FR12 always-on listening with the mock source against the Prism mock. Prism answers
// every chunk with one example segment (speak_text "string"), so speech and stream
// telemetry are exercised too.

test('always listening is off on launch; on shows the indicator and streams chunks; off ends the session', async ({
  page,
}) => {
  await openWith(page);
  const toggle = page.getByTestId('always-toggle');
  await expect(toggle).toHaveAttribute('aria-checked', 'false');
  await expect(page.getByTestId('listening-indicator')).toHaveCount(0);

  const created = page.waitForResponse((r) => r.url().endsWith('/v1/sessions') && r.request().method() === 'POST');
  const chunk = page.waitForRequest((r) => /\/v1\/sessions\/[^/]+\/frames$/.test(r.url()));
  const telemetry = page.waitForResponse((r) => r.url().endsWith('/v1/telemetry/latency'));
  await toggle.click();

  expect((await created).status()).toBe(201);
  await expect(page.getByTestId('listening-indicator')).toBeVisible();
  await expect(page.getByTestId('always-countdown')).toContainText('Turns off in');
  await expect(page.getByTestId('listen-button')).toBeDisabled();

  const request = await chunk;
  expect(request.headers()['content-type']).toContain('multipart/form-data');
  const response = await request.response();
  expect(response?.status()).toBe(200);

  await expect(page.getByTestId('transcript-latest')).toHaveText('string');
  await expect.poll(() => spoken(page)).toContain('string');
  const report = await telemetry;
  expect(report.status()).toBe(204); // Prism validated the stream-mode LatencyReport
  expect(report.request().postDataJSON()).toMatchObject({ mode: 'stream', segment_id: 'string', source: 'mock' });

  await page.screenshot({ path: 'test-results/always-listening.png' });

  const ended = page.waitForResponse((r) => /\/v1\/sessions\/[^/]+$/.test(r.url()) && r.request().method() === 'DELETE');
  await toggle.click();
  expect((await ended).status()).toBe(200);
  await expect(page.getByTestId('listening-indicator')).toHaveCount(0);
  await expect(toggle).toHaveAttribute('aria-checked', 'false');
  await expect(page.getByTestId('notice-text')).toHaveText('Always listening is off.');
  await expect(page.getByTestId('listen-button')).toBeEnabled();
});

test('always listening is off again after a reload', async ({ page }) => {
  await openWith(page);
  await page.getByTestId('always-toggle').click();
  await expect(page.getByTestId('listening-indicator')).toBeVisible();
  await page.reload();
  await expect(page.getByTestId('health-status')).toContainText('Server ready');
  await expect(page.getByTestId('always-toggle')).toHaveAttribute('aria-checked', 'false');
  await expect(page.getByTestId('listening-indicator')).toHaveCount(0);
});
