import { defineConfig, devices } from '@playwright/test';

// E2E on the Expo web build against the REAL FastAPI server from ../backend
// (run with `npm run test:e2e:real`; needs uv). Three server instances, one per
// behavior, so each assertion is deterministic:
//   8001  threshold 0   -> every clip with hands is `recognized`
//   8002  threshold 1   -> every clip with hands is `low_confidence`
//   8003  backend dev-fake model with ASL_API_KEY set -> 401 without the key
// The model dirs hold only labels.json + config.json (no weights), so the server
// uses its stub landmarks + fake classifier; the thresholds are real server logic.
export const REAL = {
  confident: 'http://localhost:8001',
  unsure: 'http://localhost:8002',
  keyed: 'http://localhost:8003',
  apiKey: 'e2e-secret',
};
const WEB_PORT = 8091;

function server(port: number, modelDir: string, apiKey?: string) {
  return {
    command: `node scripts/real-api.mjs ${port} ${modelDir}${apiKey ? ` ${apiKey}` : ''}`,
    // /v1/health answers 401 when a key is set; Playwright treats any status < 404 as up.
    url: `http://localhost:${port}/v1/health`,
    reuseExistingServer: !process.env.CI,
    timeout: 120_000,
  };
}

export default defineConfig({
  testDir: './e2e',
  testMatch: 'real-backend.spec.ts',
  timeout: 60_000,
  expect: { timeout: 15_000 },
  retries: process.env.CI ? 1 : 0,
  reporter: [['list'], ['html', { open: 'never', outputFolder: 'playwright-report-real' }]],
  outputDir: 'test-results-real',
  use: {
    baseURL: `http://localhost:${WEB_PORT}`,
    trace: 'retain-on-failure',
    ...devices['Pixel 7'],
    // The server sends no CORS headers: the native app doesn't need them, but the
    // web build (localhost:8091 -> :8001) does. Test-only workaround.
    launchOptions: { args: ['--disable-web-security'] },
  },
  webServer: [
    server(8001, 'e2e/fixtures/models/always-confident'),
    server(8002, 'e2e/fixtures/models/never-confident'),
    server(8003, '../backend/tests/fixtures/models/dev-fake', REAL.apiKey),
    {
      command: `npx expo start --web --port ${WEB_PORT}`,
      url: `http://localhost:${WEB_PORT}`,
      env: { CI: '1' },
      reuseExistingServer: !process.env.CI,
      timeout: 180_000,
    },
  ],
});
