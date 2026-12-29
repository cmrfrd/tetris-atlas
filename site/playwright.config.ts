import { defineConfig, type PlaywrightTestConfig } from '@playwright/test';
import { ARTIFACTS, SITE_URL } from './server/site';

const theme = '**/theme.e2e.ts';
const published = ['**/production.e2e.ts', '**/prefetch.e2e.ts', theme];
const benchmarks = ['**/performance.e2e.ts'];
const viewer = './tests/browser/viewer.ts';

// The server prints its bound address. Playwright exports it to the baseURL fixture.
function server(command: string) {
  return {
    command,
    wait: { stdout: /(?<PLAYWRIGHT_TEST_BASE_URL>http:\/\/127\.0\.0\.1:\d+)/ },
    env: { FORCE_COLOR: '0' },
  };
}

const explorer = ['**/explorer/*.e2e.ts', theme];
const preview = 'bun run preview --host 127.0.0.1 --port 0';
const targets = {
  local: {
    testMatch: explorer,
    globalSetup: './tests/browser/require-graph.ts',
    webServer: server(preview),
  },
  standalone: {
    testMatch: explorer,
    grepInvert: /@indexed/,
    // A fresh portable build contains only index.html. Exercise Vite's real
    // missing-index response even when the developer has a complete graph.
    webServer: server(`ATLAS_GRAPH=./dist ${preview}`),
  },
  viewer: { testMatch: published, globalSetup: viewer },
  benchmark: { testMatch: benchmarks, globalSetup: viewer },
  production: {
    testMatch: [...published, ...benchmarks],
    webServer: server('bun run preview:production'),
  },
  live: { testMatch: published },
} satisfies Record<string, PlaywrightTestConfig>;

const target = Bun.env.ATLAS_TARGET ?? 'local';
if (!Object.hasOwn(targets, target)) throw new Error(`Unknown browser test target: ${target}`);
// Isolated browser contexts share one local server. Serialize measurements and live traffic.
const parallel = target === 'local' || target === 'standalone' || target === 'viewer';

export default defineConfig({
  ...targets[target as keyof typeof targets],
  testDir: './tests/browser',
  outputDir: ARTIFACTS + 'playwright' + (target === 'local' ? '' : '-' + target),
  timeout: 60_000,
  fullyParallel: parallel,
  workers: parallel ? 2 : 1,
  expect: { timeout: 10_000 },
  use: {
    ...(target === 'live' && { baseURL: SITE_URL }),
    actionTimeout: 8000,
    channel: Bun.env.CHROME_CHANNEL,
    viewport: { width: 1280, height: 810 },
    reducedMotion: 'reduce',
    screenshot: 'only-on-failure',
  },
});
