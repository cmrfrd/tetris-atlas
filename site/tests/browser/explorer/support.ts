import { expect, type APIRequestContext, type Locator, type Page } from '@playwright/test';
import type { Manifest } from '../../../src/engine/archive-format';
import { PARTITIONS } from '../../../src/engine/network';
import { initState } from '../../../src/engine/board';
import { stateId } from '../../../src/engine/state-id';
import { loadGame } from '../../fixture';
import { openEmptyBoard, THREE_DRAWS } from '../board';
import { button } from '../fixtures';

export const standalone = Bun.env.ATLAS_TARGET === 'standalone';
export const start = stateId(initState());
export const firstBag = loadGame().slice(0, 7);
export const marker = (page: Page) => page.locator('.atlas .marker');
export const neighborhood = (page: Page) => page.locator('.neighborhood');
export const network = (page: Page) => page.locator('.web');

// Read the painted comparison, independent of how the browser handles touch hover.
export function outlinedSpokes(page: Page) {
  return page.locator('.atlas .cycle-guide .spoke:not([aria-current])').evaluateAll((spokes) =>
    spokes
      .filter((s) => getComputedStyle(s.querySelector('.class-mark')!).stroke !== 'none')
      .map((s) => Number(s.getAttribute('data-draw'))),
  );
}

// WebKit on macOS includes native buttons in the tab order with Option+Tab.
export async function tabKey(page: Page, browserName: string) {
  return browserName === 'webkit' && (await page.evaluate(() => navigator.platform.startsWith('Mac')))
    ? 'Alt+Tab'
    : 'Tab';
}

// Only tests that need the server's actual counts or ranges issue a separate request.
export async function nativeIndex(request: APIRequestContext): Promise<Manifest> {
  const response = await request.get('/atlas/index.json');
  expect(response.status()).toBe(200);
  const manifest: Manifest = await response.json();
  expect(manifest.complete).toBe(true);
  return manifest;
}

export async function openExplorer(page: Page, url = '/') {
  await openEmptyBoard(page, url);
  await expect(marker(page)).toHaveCount(1);
}

export async function openMerged(page: Page) {
  await openExplorer(page);
  await button(page, 'Show 3 draws').click();
  await expect(button(page, 'Merge paths')).toHaveAttribute('aria-pressed', 'true');
  await expect(neighborhood(page).locator('.choice')).toHaveCount(THREE_DRAWS.emptyBoardStates);
}

export async function openIndexedExplorer(page: Page) {
  await openExplorer(page);
  await expect(network(page).locator('[data-positions]')).toHaveCount(PARTITIONS);
}

/** Record page and layer requests from this point on, excluding the manifest. */
export function trackGraphReads(page: Page) {
  const reads: string[] = [];
  page.on('request', (request) => {
    if (/^\/atlas\/(pages|layer-)/.test(new URL(request.url()).pathname)) reads.push(request.url());
  });
  return reads;
}

export async function openNetwork(page: Page) {
  await openExplorer(page);
  await button(page, 'Network view').click();
  await expect(marker(page)).toBeVisible();
}

// The camera can move between the actionability check and pointer delivery.
// Confirm the browser's hit test separately from the tooltip assertions.
export async function hoverTarget(target: Locator) {
  await expect
    .poll(async () => {
      await target.hover();
      return target.evaluate((el) => el.matches(':hover'));
    })
    .toBe(true);
}

// Supply exact draw indices or global ranks on the UI thread. The worker still computes
// the placement for each draw and the archive still reads real pages.
export async function nextSamples(page: Page, ...samples: number[]) {
  await page.evaluate((values) => {
    const original = crypto.getRandomValues.bind(crypto);
    Object.defineProperty(crypto, 'getRandomValues', {
      configurable: true,
      value: (words: ArrayBufferView<ArrayBuffer>) => {
        if (words instanceof Uint32Array && words.length === 1 && values.length) {
          words[0] = values.shift()!;
          if (!values.length) Reflect.deleteProperty(crypto, 'getRandomValues');
          return words;
        }
        return original(words);
      },
    });
  }, samples);
}

// The browser can acknowledge emulation before it delivers the change to the viewer.
export async function enableMotion(page: Page) {
  const changed = page.evaluate(() => {
    const reduced = matchMedia('(prefers-reduced-motion: reduce)');
    if (reduced.matches)
      return new Promise<void>((resolve) =>
        reduced.addEventListener('change', () => resolve(), { once: true }),
      );
  });
  await page.emulateMedia({ reducedMotion: 'no-preference' });
  await changed;
  // WebKit can notify the test's MediaQueryList before the application's.
  // Let both observers and the initial layout settle before freezing time.
  await page.evaluate(async () => {
    await document.fonts.ready;
    await new Promise<void>((resolve) =>
      requestAnimationFrame(() => requestAnimationFrame(() => resolve())),
    );
  });
}

export async function freezeMotion(page: Page) {
  await enableMotion(page);
  await page.clock.install();
  await page.clock.pauseAt(new Date(Date.now() + 1000));
}
