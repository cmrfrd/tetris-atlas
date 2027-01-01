import { expect, type Page } from '@playwright/test';
import { button, enabledPosition, holdRequests, test } from './fixtures';
import { PREVIEW_IMAGE, sharing, SITE_URL } from '../../server/site';
import type { Manifest } from '../../src/engine/archive-format';
import { checkIndexedBoard, openEmptyBoard, OPENING_ID, THREE_DRAWS } from './board';

// Depth three has hundreds of interactive SVG buttons. Query the controls
// in their own region to avoid traversing that tree for every playback step.
const playback = (page: Page, name: string) =>
  page.locator('.game').getByRole('button', { name, exact: true });
const manifest = '**/atlas/index.json';
const layers = '**/atlas/layer-*.bin';

async function jump(page: Page, value: string) {
  await enabledPosition(page).fill(value);
  await enabledPosition(page).press('Enter');
}

test.describe('Link previews', () => {
  test.use({ javaScriptEnabled: false });

  test('sharing and search metadata work without running the viewer', async ({ page }) => {
    const response = await page.goto('/');
    expect(response?.status()).toBe(200);
    expect(response?.headers()['x-robots-tag'] ?? '').not.toMatch(/noindex/i);
    await expect(page).toHaveTitle(sharing.title);
    await expect(page.locator('link[rel="canonical"]')).toHaveAttribute('href', SITE_URL);
    await expect(page.getByText(sharing.description, { exact: true })).toBeVisible();
    const meta = (key: string) =>
      page.locator(`meta[${key.startsWith('og:') ? 'property' : 'name'}="${key}"]`);
    const image = new URL(PREVIEW_IMAGE, SITE_URL);
    for (const [key, value] of Object.entries({
      description: sharing.description,
      'og:site_name': 'Tetris Atlas',
      'og:type': 'website',
      'og:url': SITE_URL,
      'og:image:type': 'image/png',
      'og:image:width': '1200',
      'og:image:height': '630',
      'twitter:card': 'summary_large_image',
    }))
      await expect(meta(key)).toHaveAttribute('content', value);
    for (const prefix of ['og', 'twitter']) {
      await expect(meta(prefix + ':title')).toHaveAttribute('content', sharing.title);
      await expect(meta(prefix + ':description')).toHaveAttribute('content', sharing.description);
      await expect(meta(prefix + ':image')).toHaveAttribute('content', image.href);
      await expect(meta(prefix + ':image:alt')).toHaveAttribute('content', sharing.imageAlt);
    }
    const site = await page.locator('script[type="application/ld+json"]').textContent();
    expect(JSON.parse(site!)).toMatchObject({
      '@context': 'https://schema.org',
      '@type': 'WebSite',
      name: 'Tetris Atlas',
      url: SITE_URL,
    });

    // Check the bytes served on this origin, including the PNG's IHDR dimensions.
    // Native image viewers expose different DOMs with scripting disabled.
    const preview = await page.goto(image.pathname);
    expect(preview?.status()).toBe(200);
    expect(preview?.headers()['content-type']).toBe('image/png');
    const png = await preview!.body();
    expect(png.subarray(0, 8).toString('hex')).toBe('89504e470d0a1a0a');
    expect(png.subarray(12, 16).toString()).toBe('IHDR');
    expect([png.readUInt32BE(16), png.readUInt32BE(20)]).toEqual([1200, 630]);
  });

  test('the sitemap lists only the canonical viewer', async ({ page }) => {
    const robots = await page.goto('/robots.txt');
    expect(robots?.status()).toBe(200);
    expect(await robots!.text()).toContain(`Sitemap: ${SITE_URL}sitemap.xml`);
    const sitemap = await page.goto('/sitemap.xml');
    expect(sitemap?.status()).toBe(200);
    expect(sitemap?.headers()['content-type']).toContain('xml');
    const xml = await sitemap!.text();
    const urls = await page.evaluate((source) => {
      const doc = new DOMParser().parseFromString(source, 'application/xml');
      return [...doc.querySelectorAll('urlset url loc')].map((loc) => loc.textContent);
    }, xml);
    expect(urls).toEqual([SITE_URL]);
  });
});

test('the opening is paused on mobile and Play makes no more graph requests', async ({
  page,
}) => {
  await page.setViewportSize({ width: 390, height: 844 });
  await page.emulateMedia({ reducedMotion: 'no-preference' });
  const requests: string[] = [];
  page.on('request', (request) => {
    const url = new URL(request.url());
    if (url.pathname.startsWith('/atlas/')) requests.push(url.pathname);
  });
  await page.goto('/');
  const graph = page.locator('.neighborhood');
  const board = page.locator('#board');
  await expect(board).toBeInViewport();
  await expect(graph).toHaveAttribute('data-state', OPENING_ID);
  await expect(graph).toHaveAttribute('data-merged', 'true');
  await expect(graph.locator('.choice[data-paths="6"]')).toHaveCount(4);
  await expect(enabledPosition(page)).toHaveValue('3');
  await expect(button(page, 'Play')).toBeEnabled();
  expect(await checkIndexedBoard(page)).toBe(OPENING_ID);
  expect(requests).toEqual([
    '/atlas/index.json',
    expect.stringMatching(/^\/atlas\/pages-/),
    expect.stringMatching(/^\/atlas\/layer-/),
  ]);
  const openingReads = requests.length;
  await button(page, 'Play').click();
  await expect(button(page, 'Pause to browse')).toBeVisible();
  await expect(board).not.toHaveAttribute('data-state', OPENING_ID);
  expect(requests).toHaveLength(openingReads);
  await button(page, 'Pause to browse').click();
  await expect(enabledPosition(page)).toHaveValue(/^\d+$/);
  await expect(page.locator('.neighborhood')).toHaveAttribute(
    'data-state',
    (await board.getAttribute('data-state'))!,
  );
  await expect(button(page, 'Play')).toBeEnabled();
  expect(requests.slice(openingReads).some((path) => path.startsWith('/atlas/layer-'))).toBe(true);
});

test('the shipped files cover distant positions and search using same-origin static reads', async ({
  page,
}) => {
  const files: string[] = [];
  page.on('response', (response) => {
    const url = new URL(response.url());
    if (!url.pathname.startsWith('/atlas/')) return;
    expect(url.origin).toBe(new URL(page.url()).origin);
    expect(response.status()).toBe(200);
    expect(response.request().headers().range).toBeUndefined();
    files.push(url.pathname);
  });
  await openEmptyBoard(page);
  await expect(enabledPosition(page)).toHaveValue('1');
  await jump(page, '210005');
  await expect(enabledPosition(page)).toHaveValue('210005');
  await checkIndexedBoard(page);
  await button(page, 'Find by State ID').click();
  const field = page.getByRole('textbox', { name: 'State ID' });
  await field.fill('297X');
  await field.press('Enter');
  await expect(page.locator('#board')).toHaveAttribute('data-state', '297X');
  expect(await checkIndexedBoard(page)).toBe('297X');
  expect(files).toContain('/atlas/index.json');
  expect(files.some((file) => file.startsWith('/atlas/pages-'))).toBe(true);
  expect(files.some((file) => file.startsWith('/atlas/layer-'))).toBe(true);
});

test('a slow index cannot block the board, a complete bag, or switching views on mobile', async ({
  page,
}) => {
  await page.setViewportSize({ width: 390, height: 844 });
  // Hold delivery of a real, successful response. Pausing the network itself
  // would also test the request deadline whenever a busy runner takes more
  // than eight seconds to click through the bag. Stalls are tested separately.
  await page.addInitScript(() => {
    const ready = new Promise<void>((resolve) =>
      window.addEventListener('release-index', () => resolve(), { once: true }),
    );
    window.fetch = new Proxy(window.fetch, {
      async apply(request, receiver, args) {
        const response = await Reflect.apply(request, receiver, args);
        if (!response.url.endsWith('/atlas/index.json')) return response;
        const bytes = await response.arrayBuffer();
        await ready;
        return new Response(bytes, response);
      },
    });
  });
  try {
    await openEmptyBoard(page);
    await expect(button(page, 'Random')).toBeDisabled();
    for (const [i, piece] of [...'LZTJSIO'].entries()) {
      await button(page, 'Play ' + piece).click();
      await expect(page.locator('.choice')).toHaveCount(6 - i || 7);
    }
    const id = await checkIndexedBoard(page);
    expect(id).not.toBe('3Z');
    await button(page, 'Network view').click();
    await expect(page.locator('.atlas .marker')).toHaveAttribute('data-state', id);
    await button(page, 'Interactive').click();
    await expect(page.locator('#board')).toHaveAttribute('data-state', id);
  } finally {
    await page.evaluate(() => window.dispatchEvent(new Event('release-index')));
  }
  await expect(enabledPosition(page)).toHaveValue(/^\d+$/);
  await checkIndexedBoard(page);
});

test('only a loaded index can open a distant group during startup or retry', async ({ page }) => {
  const first = Promise.withResolvers<void>();
  const retry = Promise.withResolvers<void>();
  let requests = 0;
  await page.route(manifest, async (route) => {
    if (++requests === 1) {
      await first.promise;
      await route.fulfill({ status: 404 });
    } else {
      await retry.promise;
      await route.continue();
    }
  });

  const target = page.locator('.web [data-group="126"][data-class="8"] .hit');
  const marker = page.locator('.atlas .marker');
  async function checkSuspended(message: string) {
    await button(page, 'Network view').click();
    await target.hover();
    // A real pointer click can arrive even if the group is marked disabled.
    await target.click({ force: true });
    await expect(button(page, 'Play')).toBeEnabled();
    await expect(page.locator('.travel')).toHaveCount(0);
    await expect(marker).toHaveAttribute('data-state', '3Z');
    await expect(button(page, 'Back one piece')).toBeDisabled();
    await target.hover();
    await expect(page.locator('.tip')).toContainText(message);
    await page.locator('.outgoing [data-piece="I"]').press('Shift+Enter');
    await marker.click();
    expect(await checkIndexedBoard(page)).toBe('3Z');
    await expect(button(page, 'Back one piece')).toBeDisabled();
  }

  try {
    await openEmptyBoard(page);
    await checkSuspended('Loading position index');
    first.resolve();
    await expect(button(page, 'Retry')).toBeVisible();
    await checkSuspended('Position index unavailable');
    await button(page, 'Retry').click();
    await expect(button(page, 'Random')).toBeDisabled();
    await checkSuspended('Loading position index');
  } finally {
    first.resolve();
    retry.resolve();
  }
  await expect(enabledPosition(page)).toHaveValue('1');
  expect(requests).toBe(2);
  await button(page, 'Network view').click();
  await target.click();
  await expect(enabledPosition(page)).toHaveValue('1');
  expect(await checkIndexedBoard(page)).toBe('9CQZ');
  await button(page, 'Network view').click();
  await expect(marker).toHaveAttribute('data-state', '9CQZ');
  await page.keyboard.press('Escape');
  await expect(marker).toHaveAttribute('data-state', '3Z');
  await expect(button(page, 'Back one piece')).toBeDisabled();
});

test('autoplay keeps rendering through a refill after losing the network', async ({
  page,
  context,
}) => {
  await openEmptyBoard(page);
  await expect(enabledPosition(page)).toHaveValue('1');
  await button(page, 'Show 3 draws').click();
  const graph = page.locator('.neighborhood');
  await expect(graph).toHaveAttribute('data-merged', 'true');
  await expect(graph.locator('.choice')).toHaveCount(THREE_DRAWS.emptyBoardStates);
  await context.setOffline(true);
  const reads: string[] = [];
  page.on('request', (request) => {
    if (request.url().includes('/atlas/')) reads.push(request.url());
  });
  await page.evaluate(() => {
    const board = document.querySelector('#board')!;
    let changes = 0;
    new MutationObserver(() => {
      board.setAttribute('data-changes', String(++changes));
    }).observe(board, { attributes: true, attributeFilter: ['data-state'] });
  });
  for (let i = 0; i < 3; i++) await playback(page, 'Speed up').click();
  await playback(page, 'Play').click();
  await page.waitForFunction(
    () => Number(document.querySelector('#board')?.getAttribute('data-changes')) > 7,
    undefined,
    { timeout: 10_000 },
  );
  expect(reads).toEqual([]);
  await playback(page, 'Pause').click();
  await expect(playback(page, 'Step forward')).toBeEnabled();
  const before = await checkIndexedBoard(page);
  await expect(graph).toHaveAttribute('data-merged', 'true');
  await expect(graph.locator('.choice[data-paths]').first()).toBeAttached();
  await playback(page, 'Step forward').click();
  await expect(page.locator('#board')).not.toHaveAttribute('data-state', before);
  await checkIndexedBoard(page);
  await context.setOffline(false);
  await playback(page, 'Restart').click();
  await expect(page.locator('#board')).toHaveAttribute('data-state', '3Z');
  await expect(graph.locator('.choice')).toHaveCount(THREE_DRAWS.emptyBoardStates);
  await expect(enabledPosition(page)).toHaveValue('1');
});

test('a dropped index request and a transient gateway failure recover on their own', async ({
  page,
}) => {
  // Keep interception active across the retry. Removing a one-shot route
  // can disable interception while the browser issues its next request.
  let indexRequests = 0;
  let bundleRequests = 0;
  await page.route(manifest, (route) =>
    ++indexRequests === 1 ? route.abort('connectionreset') : route.continue(),
  );
  await page.route(layers, (route) =>
    ++bundleRequests === 1 ? route.fulfill({ status: 503 }) : route.continue(),
  );
  await page.goto('/');
  await expect(enabledPosition(page)).toHaveValue('3');
  expect(indexRequests).toBe(2);
  expect(bundleRequests).toBe(2);
  await button(page, 'Restart').click();
  await expect(enabledPosition(page)).toHaveValue('1');
  await button(page, 'Next page').click();
  await expect(enabledPosition(page)).toHaveValue('201');
  await checkIndexedBoard(page);
});

test('reconnecting loads the index at the current board without restarting the game', async ({
  page,
  context,
}) => {
  await page.route(manifest, (route) => route.abort());
  await openEmptyBoard(page);
  await expect(page.getByText('Position index unavailable.')).toBeVisible();
  await context.setOffline(true);
  await button(page, 'Play I').click();
  await expect(page.locator('.choice')).toHaveCount(6);
  const id = await checkIndexedBoard(page);
  await page.unroute(manifest);
  await context.setOffline(false);
  await expect(enabledPosition(page)).toHaveValue(/^\d+$/);
  expect(await checkIndexedBoard(page)).toBe(id);
  await expect(button(page, 'Back one piece')).toBeEnabled();
});

test('a damaged directory on a phone can be retried without covering the position controls', async ({
  page,
}) => {
  await page.setViewportSize({ width: 375, height: 667 });
  await page.route(
    '**/atlas/pages-*.bin',
    (route) => route.fulfill({ status: 200, body: 'damaged' }),
    { times: 1 },
  );
  await page.goto('/');
  const message = page.locator('.detail-issue');
  await expect(message).toContainText('Couldn’t read this part of the graph.');
  const banner = (await message.boundingBox())!;
  const controls = (await page.locator('.collection').boundingBox())!;
  expect(banner.y + banner.height).toBeLessThanOrEqual(controls.y);
  await expect(button(page, 'Retry')).toBeInViewport();
  expect(await checkIndexedBoard(page)).toBe(OPENING_ID);
  await button(page, 'Retry').click();
  await expect(enabledPosition(page)).toHaveValue('3');
  await expect(message).toHaveCount(0);
  await button(page, 'Restart').click();
  await expect(enabledPosition(page)).toHaveValue('1');
  await button(page, 'Next page').click();
  await expect(enabledPosition(page)).toHaveValue('201');
  await checkIndexedBoard(page);
});

test('State ID search retains the query and current board across a connection loss', async ({
  page,
  context,
}) => {
  await openEmptyBoard(page);
  await expect(enabledPosition(page)).toHaveValue('1');
  await button(page, 'Find by State ID').click();
  const field = page.getByRole('textbox', { name: 'State ID' });
  await field.fill('297X');
  await context.setOffline(true);
  await field.press('Enter');
  await expect(page.locator('#state-search-error')).toHaveText(
    'Couldn’t read this part of the graph.',
  );
  await expect(field).toHaveValue('297X');
  expect(await checkIndexedBoard(page)).toBe('3Z');
  await context.setOffline(false);
  await field.press('Enter');
  await expect(page.locator('#board')).toHaveAttribute('data-state', '297X');
  expect(await checkIndexedBoard(page)).toBe('297X');
});

test('the verified State ID and Back work offline without additional reads or history', async ({
  page,
  context,
}) => {
  await openEmptyBoard(page);
  await expect(enabledPosition(page)).toHaveValue('1');
  // This group spans two depths. Finding its last board from scratch would
  // also need a page in the earlier depth, which we have never fetched.
  await button(page, 'Network view').click();
  await page.locator('.web [data-node="1"] .hit').dispatchEvent('click');
  await expect(page.locator('.detail')).toHaveAttribute('data-live', 'false');
  await expect(enabledPosition(page)).toHaveValue('1');
  const first = await checkIndexedBoard(page);
  const last = (await enabledPosition(page).getAttribute('max'))!;
  await jump(page, last);
  await expect(enabledPosition(page)).toHaveValue(last);
  const id = await checkIndexedBoard(page);
  expect(id).not.toBe(first);

  const files: string[] = [];
  page.on('request', (request) => {
    if (request.url().endsWith('.bin')) files.push(request.url());
  });
  await context.setOffline(true);
  await button(page, 'Find by State ID').press('Enter');
  const field = page.getByRole('textbox', { name: 'State ID' });
  await field.fill(id.toLowerCase());
  await field.press('Enter');
  await expect(field).toBeHidden();
  expect(await checkIndexedBoard(page)).toBe(id);
  await button(page, 'Previous inspected position').click();
  await expect(enabledPosition(page)).toHaveValue('1');
  expect(await checkIndexedBoard(page)).toBe(first);
  await button(page, 'Previous inspected position').click();
  expect(await checkIndexedBoard(page)).toBe('3Z');
  await expect(button(page, 'Back one piece')).toBeDisabled();
  expect(files).toEqual([]);
});

test('position drafts only commit on Enter and cancel without leaving Interactive', async ({
  page,
}) => {
  await openEmptyBoard(page);
  const field = enabledPosition(page);
  const dots = page.locator('.shelf canvas');
  await expect(field).toHaveValue('1');
  await field.fill('201');
  await field.press('Tab');
  await expect(field).toHaveValue('1');
  await expect(dots).toHaveAccessibleName('Positions 1 through 200');
  expect(await checkIndexedBoard(page)).toBe('3Z');
  await field.fill('201');
  await field.press('Escape');
  await expect(field).toHaveValue('1');
  await expect(field).not.toBeFocused();
  for (const invalid of ['', '0', '2.5', '210006']) {
    await field.fill(invalid);
    await field.press('Enter');
    await expect(field).toHaveValue(invalid);
    await expect(field).toBeFocused();
    await field.press('Tab');
    await expect(field).toHaveValue('1');
    expect(await checkIndexedBoard(page)).toBe('3Z');
  }
  await field.fill('201');
  await button(page, 'Next board in group').click();
  await expect(field).toHaveValue('2');
  expect(await checkIndexedBoard(page)).toBe('CQZ');
  await jump(page, '201');
  await expect(field).toHaveValue('201');
  await expect(dots).toHaveAccessibleName('Positions 201 through 400');
  expect(await checkIndexedBoard(page)).not.toBe('CQZ');
  await field.fill('3');
  await field.press('Escape');
  await expect(field).toHaveValue('201');
  await page.keyboard.press('Escape');
  await expect(button(page, 'Interactive')).toBeVisible();
});

test('a cached directory with the wrong length cannot substitute the empty board for position 2', async ({
  page,
}) => {
  await page.route(manifest, async (route) => {
    const response = await route.fetch();
    const index: Manifest = await response.json();
    const rootGroup = index.runs[0]![0];
    const later = index.runs.findIndex(([group, depth]) => group === rootGroup && depth > 0);
    expect(later).toBeGreaterThan(0);
    index.hashes[later] = index.hashes[0]!;
    await route.fulfill({ json: index });
  });
  await openEmptyBoard(page);
  await expect(enabledPosition(page)).toHaveValue('1');
  await jump(page, '2');
  await expect(button(page, 'Retry')).toBeVisible();
  await expect(enabledPosition(page)).toHaveValue('1');
  expect(await checkIndexedBoard(page)).toBe('3Z');
  await expect(button(page, 'Back one piece')).toBeDisabled();

  await page.unroute(manifest);
  await openEmptyBoard(page);
  await expect(enabledPosition(page)).toHaveValue('1');
  await jump(page, '2');
  await expect(enabledPosition(page)).toHaveValue('2');
  expect(await checkIndexedBoard(page)).toBe('CQZ');
});

test('a pending draw keeps the confirmed board, family and page together until it succeeds', async ({
  page,
}) => {
  await openEmptyBoard(page);
  await expect(enabledPosition(page)).toHaveValue('1');
  await jump(page, '201');
  await expect(enabledPosition(page)).toHaveValue('201');
  const parent = await checkIndexedBoard(page);
  const detail = page.locator('.detail');
  const family = await detail.getAttribute('data-group');
  const total = await page.locator('.address .total').textContent();
  const draw = page.locator('.choice[data-path="I"]');
  const target = await draw.getAttribute('data-target');
  await holdRequests(page, '**/atlas/*.bin', 'all', async (started) => {
    await draw.dispatchEvent('click');
    await started;
    await expect(page.locator('#board')).toHaveAttribute('aria-busy', 'true');
    await expect(page.locator('#ordinal')).toBeDisabled();
    expect(await detail.getAttribute('data-group')).toBe(family);
    await expect(page.locator('#ordinal')).toHaveValue('201');
    await expect(page.locator('.address .total')).toHaveText(total!);
    await expect(page.locator('.shelf canvas')).toHaveAccessibleName('Positions 201 through 400');
    await expect(page.locator('#board')).toHaveAttribute('data-state', parent);
    await expect(page.locator('.neighborhood')).toHaveAttribute('data-state', parent);
    await expect(button(page, 'Play')).toBeDisabled();
    await expect(page.locator('.choice[aria-disabled="true"]')).toHaveCount(7);
    await expect(page.locator('.choice[tabindex="0"], .draw:enabled')).toHaveCount(0);
    await page.keyboard.press('ArrowRight');
    await expect(page.locator('#board')).toHaveAttribute('data-state', parent);
  });
  await expect(page.locator('#board')).toHaveAttribute('data-state', target!);
  await expect(detail).not.toHaveAttribute('data-group', family!);
  await expect(enabledPosition(page)).toHaveValue(/^\d+$/);
  expect(await checkIndexedBoard(page)).toBe(target);
  await button(page, 'Previous inspected position').click();
  await expect(enabledPosition(page)).toHaveValue('201');
  expect(await checkIndexedBoard(page)).toBe(parent);
});

test('Back cancels an indexed draw without consuming the previous visit or its bag', async ({
  page,
}) => {
  await openEmptyBoard(page);
  await jump(page, '2');
  await expect(enabledPosition(page)).toHaveValue('2');
  const previous = await checkIndexedBoard(page);
  await jump(page, '201');
  await expect(enabledPosition(page)).toHaveValue('201');
  const parent = await checkIndexedBoard(page);
  const board = page.locator('#board');
  const back = button(page, 'Previous inspected position');
  await holdRequests(page, layers, 'all', async (started) => {
    await page.locator('.choice[data-path="I"]').dispatchEvent('click');
    await started;
    await expect(board).toHaveAttribute('aria-busy', 'true');
    await back.click();
    await expect(board).toHaveAttribute('aria-busy', 'false');
    await expect(enabledPosition(page)).toHaveValue('201');
    expect(await checkIndexedBoard(page)).toBe(parent);
  });
  await back.click();
  await expect(enabledPosition(page)).toHaveValue('2');
  expect(await checkIndexedBoard(page)).toBe(previous);
  await back.click();
  await expect(enabledPosition(page)).toHaveValue('1');
  expect(await checkIndexedBoard(page)).toBe('3Z');
  await expect(button(page, 'Back one piece')).toBeDisabled();
  await expect(page.locator('.detail-issue')).toHaveCount(0);
});

test('truncated data never replaces the last confirmed position and retry opens the intended board', async ({
  page,
}) => {
  await openEmptyBoard(page);
  await expect(enabledPosition(page)).toHaveValue('1');
  await button(page, 'Next board in group').click();
  await expect(enabledPosition(page)).toHaveValue('2');
  const last = await checkIndexedBoard(page);
  // Playwright routing disables the HTTP cache. Simulate an immutable,
  // truncated entry that persists until the viewer explicitly reloads it.
  await page.evaluate(() => {
    let damaged: { url: string; bytes: ArrayBuffer } | undefined;
    window.fetch = new Proxy(window.fetch, {
      async apply(fetch, receiver, args) {
        const request = new Request(args[0], args[1]);
        const send = () => Reflect.apply(fetch, receiver, args);
        if (!request.url.includes('/atlas/layer-')) return send();
        if (!damaged) {
          const response = await send();
          const bytes = await response.arrayBuffer();
          if (!response.ok || !bytes.byteLength) throw new Error('Expected a valid bundle');
          damaged = { url: request.url, bytes: bytes.slice(0, bytes.byteLength / 2) };
        }
        if (request.url === damaged.url && request.cache !== 'reload')
          return new Response(damaged.bytes);
        return send();
      },
    });
  });
  await jump(page, '150000');
  await expect(page.getByText('Couldn’t open that position.')).toBeVisible();
  await expect(button(page, 'Play')).toBeEnabled();
  await expect(enabledPosition(page)).toHaveValue('2');
  expect(await checkIndexedBoard(page)).toBe(last);
  await button(page, 'Retry').click();
  await expect(enabledPosition(page)).toHaveValue('150000');
  expect(await checkIndexedBoard(page)).not.toBe(last);
  await button(page, 'Previous inspected position').click();
  expect(await checkIndexedBoard(page)).toBe(last);
});

test('a stalled selection times out and a late response cannot undo the next move', async ({
  page,
}) => {
  await openEmptyBoard(page);
  await expect(enabledPosition(page)).toHaveValue('1');
  await holdRequests(page, layers, 'next', async (started) => {
    await jump(page, '150000');
    await started;
    await expect(page.locator('#board')).toHaveAttribute('aria-busy', 'true');
    await expect(page.locator('#ordinal')).toBeDisabled();
    await expect(page.locator('#ordinal')).toHaveValue('1');
    await expect(button(page, 'Play')).toBeEnabled({ timeout: 15_000 });
    await expect(enabledPosition(page)).toHaveValue('1');
    await expect(page.locator('#board')).toHaveAttribute('data-state', '3Z');
    await button(page, 'Play O').click();
    await expect(page.locator('.choice')).toHaveCount(6);
  });
  await expect(enabledPosition(page)).toHaveValue(/^\d+$/);
  await expect(button(page, 'Retry')).toHaveCount(0);
  expect(await checkIndexedBoard(page)).not.toBe('3Z');
});
