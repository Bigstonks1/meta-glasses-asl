import { expect, test } from '@playwright/test';

import { listenOnce, openWith } from './helpers';

test('trials: labeled runs, running stats, telemetry per trial, CSV fallback', async ({ page }) => {
  await openWith(page);
  await page.getByTestId('trials-button').click();
  await expect(page.getByTestId('trials-title')).toBeVisible();
  await expect(page.getByTestId('e2e-median')).toHaveText('n/a');

  await page.getByTestId('network-hotspot').click();
  await page.getByTestId('target-minus').click();
  await expect(page.getByTestId('target-count')).toHaveText('40');
  await page.getByTestId('target-plus').click();
  await expect(page.getByTestId('target-count')).toHaveText('50');

  const reports: Record<string, unknown>[] = [];
  page.on('request', (r) => {
    if (r.url().endsWith('/v1/telemetry/latency')) reports.push(r.postDataJSON());
  });

  for (let n = 1; n <= 3; n++) {
    await expect(page.getByTestId('run-trial')).toHaveText(`Run trial ${n}`);
    await listenOnce(page, 'run-trial');
    await expect(page.getByTestId('trial-progress')).toContainText(`${n} of 50 valid trials`);
  }

  await expect(page.getByTestId('e2e-median')).toHaveText(/^\d+\.\d\d s$/);
  await expect(page.getByTestId('e2e-p90')).toContainText('p90');
  await expect(page.getByTestId('stage-medians')).toContainText('Median server 466 ms'); // contract example timings
  await expect(page.getByTestId('trial-3')).toBeVisible();

  await expect.poll(() => reports.length).toBe(3);
  for (const r of reports) {
    expect(r).toMatchObject({ network: 'hotspot', source: 'mock', tts_start_ms_epoch: expect.any(Number) });
  }
  // One session_id per batch.
  expect(new Set(reports.map((r) => r.session_id)).size).toBe(1);

  // Headless Chromium has no share sheet: the CSV is shown to copy.
  await page.getByTestId('share-csv').click();
  const csv = page.getByTestId('csv-text');
  await expect(csv).toContainText('session_id,trial,capture_end_ms_epoch');
  await expect(csv).toContainText(`${reports[0].session_id},1,`);

  // The batch survives a trip back to the main screen; New session needs two taps.
  await page.getByTestId('trials-back').click();
  await page.getByTestId('trials-button').click();
  await expect(page.getByTestId('trial-progress')).toContainText('3 of 50');
  await page.getByTestId('new-session').click();
  await expect(page.getByTestId('new-session')).toHaveText('Tap again to clear');
  await page.getByTestId('new-session').click();
  await expect(page.getByTestId('trial-progress')).toContainText('0 of 50');

  // The network label is saved with the settings.
  const stored = await page.evaluate(() => JSON.parse(window.localStorage.getItem('glasssign.settings.v1') ?? '{}'));
  expect(stored.network).toBe('hotspot');
});
