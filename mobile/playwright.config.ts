import { defineConfig, devices } from '@playwright/test';

// E2E on the Expo web build with the mock frame source, against the Prism mock.
// Ports avoid Metro's default 8081 so a native dev session can run alongside.
const API_PORT = 4010;
const WEB_PORT = 8091;

export default defineConfig({
  testDir: './e2e',
  testIgnore: 'real-backend.spec.ts', // see playwright.real.config.ts
  timeout: 60_000,
  expect: { timeout: 15_000 },
  retries: process.env.CI ? 1 : 0,
  reporter: [['list'], ['html', { open: 'never' }]],
  use: {
    baseURL: `http://localhost:${WEB_PORT}`,
    trace: 'retain-on-failure',
    ...devices['Pixel 7'],
  },
  webServer: [
    {
      command: `node scripts/mock-api.mjs ${API_PORT}`,
      url: `http://localhost:${API_PORT}/v1/health`,
      reuseExistingServer: !process.env.CI,
      timeout: 60_000,
    },
    {
      command: `npx expo start --web --port ${WEB_PORT}`,
      url: `http://localhost:${WEB_PORT}`,
      env: { CI: '1' },
      reuseExistingServer: !process.env.CI,
      timeout: 180_000,
    },
  ],
});
