import { defineConfig } from '@playwright/test';
import { ARTIFACTS } from './server/site';

// The server prints its bound address. Playwright exports it to the baseURL fixture.
function server(command: string) {
  return {
    command,
    wait: { stdout: /(?<PLAYWRIGHT_TEST_BASE_URL>http:\/\/127\.0\.0\.1:\d+)/ },
    env: { FORCE_COLOR: '0' },
  };
}

export default defineConfig({
  testMatch: '**/explorer.e2e.ts',
  webServer: server('bun run preview --host 127.0.0.1 --port 0'),
  testDir: './tests/browser',
  outputDir: ARTIFACTS + 'playwright',
  timeout: 60_000,
  fullyParallel: true,
  workers: 2,
  expect: { timeout: 10_000 },
  use: {
    actionTimeout: 8000,
    channel: Bun.env.CHROME_CHANNEL,
    viewport: { width: 1280, height: 810 },
    reducedMotion: 'reduce',
    screenshot: 'only-on-failure',
  },
});
