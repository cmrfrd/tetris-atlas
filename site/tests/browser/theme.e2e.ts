import { expect, type Page } from '@playwright/test';
import { PALETTES, PIECE_COLOR, THEME_KEY } from '../../src/ui/tokens';
import { checkIndexedBoard } from './board';
import { blockMailLinks, test } from './fixtures';

const button = (page: Page, name: string) => page.getByRole('button', { name, exact: true });
const option = (page: Page, name: string) => page.getByRole('menuitemradio', { name, exact: true });
const rgb = (hex: string) => 'rgb(' + Uint8Array.fromHex(hex.slice(1)).join(', ') + ')';

async function open(page: Page) {
  await page.goto('/');
  await expect(button(page, 'Play')).toBeEnabled();
  await expect(page.locator('#board')).toHaveAttribute('data-state', '3Z');
}

async function choose(page: Page, name: 'Light' | 'Dark' | 'System') {
  await button(page, 'Theme').click();
  await option(page, name).click();
  await expect(page.getByRole('menu')).toHaveCount(0);
}

async function expectScheme(page: Page, name: keyof typeof PALETTES) {
  const colors = PALETTES[name];
  await expect(page.locator('html')).toHaveCSS('color-scheme', name);
  await expect(page.locator('html')).toHaveCSS('background-color', rgb(colors.paper));
  await expect(page.locator('.game')).toHaveCSS('background-color', rgb(colors.sky));
  await expect(page.locator('.game-id')).toHaveCSS('color', rgb(colors.graphite));
}

test.beforeEach(({ page }) => {
  page.on('pageerror', (error) => {
    throw error;
  });
});

test('System follows the device, overrides survive reload before first paint, and reset follows again', async ({
  page,
}) => {
  // The interactive ready state precedes the application module. Inspect the
  // background here to catch an initial flash of the other theme.
  await page.addInitScript(() => {
    document.addEventListener('readystatechange', () => {
      if (document.readyState === 'interactive') {
        const root = document.documentElement;
        root.dataset.firstPaper = getComputedStyle(root).backgroundColor;
      }
    });
  });
  await page.emulateMedia({ colorScheme: 'dark' });
  await open(page);
  await expectScheme(page, 'dark');
  await expect(page.locator('html')).toHaveAttribute('data-first-paper', rgb(PALETTES.dark.paper));
  await page.emulateMedia({ colorScheme: 'light' });
  await expectScheme(page, 'light');
  await choose(page, 'Dark');
  await expectScheme(page, 'dark');
  await page.reload();
  await expect(button(page, 'Play')).toBeEnabled();
  await expect(page.locator('html')).toHaveAttribute('data-first-paper', rgb(PALETTES.dark.paper));
  await expectScheme(page, 'dark');
  await page.emulateMedia({ colorScheme: 'dark' });
  await choose(page, 'Light');
  await page.reload();
  await expect(button(page, 'Play')).toBeEnabled();
  await expect(page.locator('html')).toHaveAttribute('data-first-paper', rgb(PALETTES.light.paper));
  await expectScheme(page, 'light');
  await choose(page, 'System');
  await expectScheme(page, 'dark');
  expect(await page.evaluate((key) => localStorage.getItem(key), THEME_KEY)).toBeNull();
  await page.emulateMedia({ colorScheme: 'light' });
  await expectScheme(page, 'light');
});

test('the theme menu supports keyboard selection without sending shortcuts to the game', async ({
  page,
}) => {
  await open(page);
  const trigger = button(page, 'Theme');
  await trigger.hover();
  await expect(page.getByRole('tooltip')).toHaveText('Theme');
  await trigger.press('Enter');
  await expect(option(page, 'System')).toBeChecked();
  await page.keyboard.press('l');
  await expect(option(page, 'Light')).toBeFocused();
  await page.keyboard.press('End');
  await expect(option(page, 'Dark')).toBeFocused();
  await page.keyboard.press('Enter');
  await expect(trigger).toBeFocused();
  await expectScheme(page, 'dark');
  await trigger.press('Enter');
  await expect(option(page, 'Dark')).toBeChecked();
  await page.keyboard.press('Escape');
  await expect(page.getByRole('menu')).toHaveCount(0);
  await expect(page.locator('.neighborhood')).toHaveAttribute('data-state', '3Z');
  await expect(button(page, 'Back one piece')).toBeDisabled();
});

test('the preference syncs between tabs and ignores invalid stored data', async ({
  page,
  context,
}) => {
  await page.emulateMedia({ colorScheme: 'dark' });
  await page.addInitScript((key) => localStorage.setItem(key, 'obsolete'), THEME_KEY);
  await open(page);
  await expectScheme(page, 'dark');
  const other = await context.newPage();
  await blockMailLinks(other);
  await other.emulateMedia({ colorScheme: 'light' });
  await open(other);
  await expectScheme(other, 'light');
  await choose(other, 'Light');
  await expectScheme(page, 'light');
  await choose(page, 'Dark');
  await expectScheme(other, 'dark');
  await choose(page, 'System');
  await expectScheme(other, 'light');
  await expectScheme(page, 'dark');
  await other.close();
});

test('blocked storage leaves the small-screen theme menu and playback usable', async ({ page }) => {
  await page.setViewportSize({ width: 320, height: 568 });
  await page.addInitScript(() => {
    Object.defineProperty(window, 'localStorage', {
      get() {
        throw new DOMException('Storage blocked', 'SecurityError');
      },
    });
  });
  await page.emulateMedia({ colorScheme: 'light' });
  await open(page);
  await button(page, 'Theme').click();
  await expect(page.getByRole('menu')).toBeInViewport({ ratio: 0.99 });
  await option(page, 'Dark').click();
  await expectScheme(page, 'dark');
  await button(page, 'Play I').click();
  await expect(page.locator('#board')).toHaveAttribute('data-state', '297X');
  await button(page, 'Play').click();
  await choose(page, 'Light');
  await expectScheme(page, 'light');
  await expect(button(page, 'Pause')).toBeEnabled();
  await expect(page.locator('#board')).not.toHaveAttribute('data-state', '297X');
  await button(page, 'Pause').click();
});

test('switching themes repaints all three canvases and the network without reloading a position', async ({
  page,
}) => {
  await page.emulateMedia({ colorScheme: 'light' });
  // Observe the viewer's own request. Only local development allows a partial graph.
  const [manifest] = await Promise.all([page.waitForResponse('**/atlas/index.json'), open(page)]);
  const local = (Bun.env.ATLAS_TARGET ?? 'local') === 'local';
  test.skip(local && manifest.status() === 204, 'No local graph');
  expect(manifest.status()).toBe(200);
  const { complete } = await manifest.json();
  test.skip(local && !complete, 'Requires full graph');
  expect(complete).toBe(true);
  const rank = page.locator('#ordinal:enabled');
  await expect(rank).toHaveValue('1');
  await rank.fill('42');
  await rank.press('Enter');
  await expect(rank).toHaveValue('42');
  const id = await checkIndexedBoard(page);
  await button(page, 'Show 2 draws').click();
  await expect(page.locator('.choice[data-path="IJ"]')).toHaveCount(1);

  const reads: string[] = [];
  page.on('request', (r) => {
    if (r.url().includes('/atlas/')) reads.push(r.url());
  });
  // Look for actual paint, avoiding subpixel boundaries that differ
  // between software rendering and accelerated canvas.
  const paints = (scheme: 'light' | 'dark') => {
    const { live, muted, dots } = PALETTES[scheme];
    return page.evaluate(
      (samples) =>
        samples.every(([selector, hex]) => {
          const canvas = document.querySelector<HTMLCanvasElement>(selector)!;
          const ctx = canvas.getContext('2d')!;
          const pixels = ctx.getImageData(0, 0, canvas.width, canvas.height).data;
          const color = parseInt(hex.slice(1), 16);
          for (let i = 0; i < pixels.length; i += 4) {
            if (pixels[i + 3] !== 255) continue;
            if (((pixels[i]! << 16) | (pixels[i + 1]! << 8) | pixels[i + 2]!) === color)
              return true;
          }
          return false;
        }),
      [
        ['#board', live],
        ['.overview-map canvas', muted],
        ['.shelf canvas', dots],
      ] as [string, string][],
    );
  };
  await expect.poll(() => paints('light')).toBe(true);
  await choose(page, 'Dark');
  await expectScheme(page, 'dark');
  await expect.poll(() => paints('dark')).toBe(true);
  await expect(rank).toHaveValue('42');
  expect(await checkIndexedBoard(page)).toBe(id);
  await expect(button(page, 'Show 2 draws')).toHaveAttribute('aria-pressed', 'true');
  await expect(page.locator('.choice[data-path="I"] .arrow')).toHaveCSS('fill', rgb(PIECE_COLOR.I));
  await expect(page.locator('.choice[data-path="I"] text')).toHaveCSS(
    'fill',
    rgb(PALETTES.dark.ink),
  );
  await choose(page, 'Light');
  await expect.poll(() => paints('light')).toBe(true);
  await expect(button(page, 'Previous inspected position')).toBeEnabled();
  expect(reads).toEqual([]);

  await button(page, 'Network view').click();
  const surface = page.locator('svg.atlas > g');
  const fit = await surface.getAttribute('transform');
  await button(page, 'Zoom in').click();
  await expect(surface).not.toHaveAttribute('transform', fit!);
  const zoom = await surface.getAttribute('transform');
  const sectors = page.locator('.atlas .sector');
  await expect(sectors.first()).toHaveCSS('color', rgb(PALETTES.light.bag0));
  await choose(page, 'Dark');
  await expect(sectors.first()).toHaveCSS('color', rgb(PALETTES.dark.bag0));
  const colors = await sectors.evaluateAll((nodes) =>
    nodes.map((el) => getComputedStyle(el).color),
  );
  expect(new Set(colors).size).toBe(5);
  const strokes = await page
    .locator('.atlas .relations path')
    .evaluateAll((paths) => [...new Set(paths.map((el) => getComputedStyle(el).stroke))]);
  expect(strokes.sort()).toEqual(colors.sort());
  await expect(surface).toHaveAttribute('transform', zoom!);
  expect(reads).toEqual([]);
});
