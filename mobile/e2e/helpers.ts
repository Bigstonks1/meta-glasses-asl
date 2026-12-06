import { type Page, expect } from '@playwright/test';

/** Records what the app asks the browser to speak and fires onstart (headless Chromium has no voices). */
export async function stubSpeech(page: Page) {
  await page.addInitScript(() => {
    const spoken: string[] = [];
    (window as unknown as { __spoken: string[] }).__spoken = spoken;
    window.speechSynthesis.speak = (u: SpeechSynthesisUtterance) => {
      spoken.push(u.text);
      setTimeout(() => u.onstart?.(new Event('start') as SpeechSynthesisEvent), 10);
      setTimeout(() => u.onend?.(new Event('end') as SpeechSynthesisEvent), 30);
    };
  });
}

export const spoken = (page: Page) => page.evaluate(() => (window as unknown as { __spoken: string[] }).__spoken);

/** Seeds the stored settings (AsyncStorage is localStorage on web) before the app boots. */
export async function openWith(page: Page, settings: Record<string, unknown> = {}) {
  await stubSpeech(page);
  await page.addInitScript((s) => {
    window.localStorage.setItem(
      'glasssign.settings.v1',
      JSON.stringify({ serverUrl: 'http://localhost:4010', apiKey: '', source: 'mock', mockSet: 'hands', ...s }),
    );
  }, settings);
  await page.goto('/');
  await expect(page.getByTestId('health-status')).toContainText('Server ready');
}

/** The request that closes a push window and returns its RecognitionResult. */
export const isWindowFinish = (url: string) => /\/v1\/sessions\/[^/]+\/recognize$/.test(url);
/** A chunk of frames sent while a window is open. */
export const isChunk = (url: string) => /\/v1\/sessions\/[^/]+\/frames$/.test(url);

/** Taps Listen, waits until a chunk of frames has gone out, taps Finish now, and waits for the result. */
export async function listenOnce(page: Page, button = 'listen-button') {
  const response = page.waitForResponse((r) => isWindowFinish(r.url()));
  const chunk = page.waitForRequest((r) => isChunk(r.url()));
  await page.getByTestId(button).click();
  await expect(page.getByTestId('recognizing')).toBeVisible();
  await chunk;
  await page.getByTestId(button).click();
  return response;
}
