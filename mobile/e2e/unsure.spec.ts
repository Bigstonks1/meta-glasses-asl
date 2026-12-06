import { expect, test } from '@playwright/test';

import { UNSURE_API } from '../playwright.config';
import { isChunk, isWindowFinish, listenOnce, openWith, spoken } from './helpers';

// Unsure results, the signer view, and robustness, on the Prism mock.
const FALLBACK = "Sorry, I didn't catch that.";

test('low_confidence: caution field, hint, unconfirmed guesses, Try again', async ({ page }) => {
  await openWith(page, { serverUrl: UNSURE_API.low_confidence });
  await listenOnce(page);

  await expect(page.getByTestId('result-status')).toHaveText('Low confidence');
  await expect(page.getByTestId('unsure-field')).toBeVisible();
  await expect(page.getByTestId('speak-text')).toHaveText(FALLBACK);
  // hands_detected_ratio 0.81 in the contract example: hands were in view, so ask for a slower sign.
  await expect(page.getByTestId('result-hint')).toHaveText('Ask the signer to sign again, a little slower.');
  await expect(page.getByTestId('predictions')).toContainText('Unconfirmed guesses. Not spoken.');
  await expect(page.getByTestId('prediction-0')).toContainText('hello');
  await expect(page.getByTestId('listen-button')).toHaveText('Try again');
  await expect.poll(() => spoken(page)).toEqual([FALLBACK]);

  // The signer view never shows the guess.
  await page.getByTestId('show-signer').click();
  await expect(page.getByTestId('signer-main')).toHaveText('Please sign again.');
  await expect(page.getByTestId('signer-view')).not.toContainText('hello');
  await page.getByTestId('signer-view').click();
  await expect(page.getByTestId('signer-view')).toHaveCount(0);

  // One tap retries.
  await listenOnce(page);
  await expect(page.getByTestId('result-status')).toHaveText('Low confidence');
  await expect.poll(() => spoken(page)).toEqual([FALLBACK, FALLBACK]);
});

test('no_hands: points at the lens and shows no guesses', async ({ page }) => {
  await openWith(page, { serverUrl: UNSURE_API.no_hands });
  await listenOnce(page);

  await expect(page.getByTestId('result-status')).toHaveText('No hands seen');
  await expect(page.getByTestId('result-hint')).toContainText('lens is uncovered');
  await expect(page.getByTestId('predictions')).toHaveCount(0);
  await expect(page.getByTestId('listen-button')).toHaveText('Try again');
  await expect.poll(() => spoken(page)).toEqual([FALLBACK]);
});

test('recognized: the signer view shows the word in large type', async ({ page }) => {
  await openWith(page);
  await listenOnce(page);
  await expect(page.getByTestId('result-status')).toHaveText('Recognized');
  await expect(page.getByTestId('listen-button')).toHaveText('Listen');
  await page.getByTestId('show-signer').click();
  await expect(page.getByTestId('signer-view')).toContainText('The app read your sign as');
  await expect(page.getByTestId('signer-main')).toHaveText('thank you');
});

test('extra taps while a request is in flight send nothing more', async ({ page }) => {
  await openWith(page);
  let requests = 0;
  await page.route('**/v1/sessions/*/recognize', async (route) => {
    requests++;
    await new Promise((r) => setTimeout(r, 1000)); // keep the request in flight
    await route.continue();
  });

  const chunk = page.waitForRequest((r) => isChunk(r.url()));
  await page.getByTestId('listen-button').click();
  await expect(page.getByTestId('recognizing')).toBeVisible();
  await chunk;
  await page.getByTestId('listen-button').click(); // Finish now
  await expect(page.getByTestId('listen-button')).toHaveText('Working');
  await page.getByTestId('listen-button').click({ force: true });
  await page.getByTestId('listen-button').click({ force: true });

  await expect(page.getByTestId('result-status')).toHaveText('Recognized');
  expect(requests).toBe(1);
});

test('server lost mid-session: clear message, Try again, and the header updates', async ({ page }) => {
  await openWith(page);
  await page.route('**/v1/**', (route) => route.abort('connectionrefused'));

  await page.getByTestId('listen-button').click();
  await page.getByTestId('listen-button').click();

  await expect(page.getByTestId('error-text')).toContainText('Could not reach the server');
  await expect(page.getByTestId('listen-button')).toHaveText('Try again');
  await expect(page.getByTestId('health-status')).toContainText("Can't reach server");
  expect(await spoken(page)).toEqual([]);

  // Server back: one tap works again.
  await page.unroute('**/v1/**');
  await listenOnce(page);
  await expect(page.getByTestId('result-status')).toHaveText('Recognized');
});

test('leaving the app during the window cancels it and sends nothing', async ({ page }) => {
  await openWith(page);
  let requests = 0;
  page.on('request', (r) => {
    if (isWindowFinish(r.url()) || r.url().endsWith('/v1/recognize/frames')) requests++;
  });

  await page.getByTestId('listen-button').click();
  await expect(page.getByTestId('recognizing')).toBeVisible();
  // What react-native-web's AppState listens to when the tab is hidden.
  await page.evaluate(() => {
    Object.defineProperty(document, 'visibilityState', { configurable: true, get: () => 'hidden' });
    document.dispatchEvent(new Event('visibilitychange'));
  });

  await expect(page.getByTestId('notice-text')).toContainText('Nothing was sent');
  await expect(page.getByTestId('listen-button')).toHaveText('Listen');
  await page.waitForTimeout(3000); // past the 2.5 s window
  expect(requests).toBe(0);
});
