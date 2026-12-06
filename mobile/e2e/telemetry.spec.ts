import { expect, test } from '@playwright/test';

import { openWith } from './helpers';

const report = (id: string) => ({
  model_id: 'transformer-hpl-vidaug-v1-onnx-int8',
  report: {
    request_id: id,
    source: 'glasses',
    mode: 'stream',
    capture_start_ms_epoch: 1000,
    capture_end_ms_epoch: 3000,
    request_sent_ms_epoch: 3010,
    response_received_ms_epoch: 3150,
    tts_start_ms_epoch: 3400,
  },
});

test('saved telemetry: counted in Settings, CSV export, cleared after a confirm', async ({ page }) => {
  await page.addInitScript((records) => {
    window.localStorage.setItem('glasssign.latencyLog.v1', JSON.stringify(records));
  }, [report('r1'), report('r2')]);
  await openWith(page);
  await page.getByTestId('settings-button').click();

  await expect(page.getByTestId('telemetry-count')).toHaveText('2 reports saved on this phone.');
  await page.getByTestId('telemetry-export').click();
  // Headless Chromium has no share sheet.
  await expect(page.getByTestId('telemetry-note')).toContainText('Could not export');
  await expect(page.getByTestId('telemetry-count')).toHaveText('2 reports saved on this phone.');

  await page.getByTestId('telemetry-clear').click();
  await expect(page.getByTestId('telemetry-count')).toHaveText('Delete 2 reports? This cannot be undone.');
  await page.getByTestId('telemetry-clear-confirm').click();

  await expect(page.getByTestId('telemetry-count')).toHaveText('0 reports saved on this phone.');
  await expect(page.getByTestId('telemetry-export')).toBeDisabled();
  expect(await page.evaluate(() => window.localStorage.getItem('glasssign.latencyLog.v1'))).toBeNull();
});
