import { expect, type Page } from '@playwright/test';
import { button, enabledPosition, setConnection, test, waitForLayer } from './fixtures';
import { checkIndexedBoard } from './board';

const bundles = '**/atlas/layer-*.bin';
const choice = (page: Page, path: string) => page.locator(`.choice[data-path="${path}"]`);

async function paused(page: Page, connection?: { saveData: boolean; effectiveType: string }) {
  await setConnection(page, connection);
  await page.goto('/');
  // The controls mount before the game worker delivers its first scene.
  await expect(page.locator('#board'), 'first game scene').toHaveAttribute('data-state', /.+/);
  await expect(button(page, 'Restart')).toBeEnabled();
  if (await page.evaluate(() => !matchMedia('(prefers-reduced-motion: reduce)').matches))
    await button(page, 'Restart').click();
  await expect(enabledPosition(page)).toHaveValue('1');
  const files: string[] = [];
  page.on('request', (request) => {
    const path = new URL(request.url()).pathname;
    if (path.startsWith('/atlas/')) files.push(path);
  });
  return files;
}

test('passing across choices briefly never fetches their slices', async ({ page }) => {
  const files = await paused(page);
  await page.clock.install();
  await page.clock.pauseAt(new Date(Date.now() + 1000));
  for (const piece of ['I', 'O', 'T']) {
    await choice(page, piece).focus();
    await expect(button(page, 'Play ' + piece)).toHaveAttribute('aria-pressed', 'true');
    await page.clock.runFor(30);
  }
  await choice(page, 'T').blur();
  await page.clock.runFor(500);
  expect(files).toEqual([]);
  expect(await checkIndexedBoard(page)).toBe('3Z');
});

test('a manual draw without hover starts its lookup while the piece is still falling', async ({
  page,
}) => {
  await page.setViewportSize({ width: 390, height: 844 });
  await page.emulateMedia({ reducedMotion: 'no-preference' });
  const files = await paused(page);
  await page.clock.install();
  await page.clock.pauseAt(new Date(Date.now() + 1000));
  await Promise.all([waitForLayer(page), page.keyboard.press('i')]);
  await expect(page.locator('#board')).toHaveAttribute('data-state', '3Z');
  await expect(page.locator('.choice[aria-current=step]')).toHaveAttribute('data-piece', 'I');
  await page.clock.runFor(750);
  await expect(page.locator('#board')).toHaveAttribute('data-state', '297X');
  await expect(enabledPosition(page)).toHaveValue('1');
  expect(files).toHaveLength(2);
});

test('resuming autoplay cancels a pending preview before the layer download', async ({ page }) => {
  const files = await paused(page);
  const gate = Promise.withResolvers<void>();
  const directories = '**/atlas/pages-*.bin';
  await page.route(directories, async (route) => {
    await gate.promise;
    await route.continue();
  });
  try {
    const started = page.waitForRequest(directories);
    await choice(page, 'O').focus();
    await started;
    await button(page, 'Play').click();
    await expect(button(page, 'Pause to browse')).toBeVisible();
  } finally {
    gate.resolve();
  }
  await page.unrouteAll({ behavior: 'wait' });
  await expect(page.locator('#board')).not.toHaveAttribute('data-state', '3Z');
  const first = await page.locator('#board').getAttribute('data-state');
  await button(page, 'Play I').hover({ force: true });
  await expect(page.locator('#board')).not.toHaveAttribute('data-state', first!);
  expect(files).toEqual([expect.stringContaining('/pages-')]);
});

test('leaving Interactive retires its preview and reopening starts a fresh lookup', async ({
  page,
}) => {
  const files = await paused(page);
  const gate = Promise.withResolvers<void>();
  const directories = '**/atlas/pages-*.bin';
  await page.route(directories, async (route) => {
    await gate.promise;
    await route.continue();
  });
  try {
    const started = page.waitForRequest(directories);
    await choice(page, 'O').focus();
    await started;
    await button(page, 'Network view').click();
    await expect(page.locator('.neighborhood')).toHaveCount(0);
  } finally {
    gate.resolve();
  }
  await page.unrouteAll({ behavior: 'wait' });
  await button(page, 'Interactive').click();
  await expect(enabledPosition(page)).toHaveValue('1');
  expect(files).toEqual([expect.stringContaining('/pages-')]);
  const target = await choice(page, 'O').getAttribute('data-target');
  await choice(page, 'O').click();
  await expect(page.locator('#board')).toHaveAttribute('data-state', target!);
  await expect(enabledPosition(page)).toHaveValue('1');
  expect(await checkIndexedBoard(page)).toBe(target);
  expect(files.filter((path) => path.includes('/layer-'))).toHaveLength(1);
});

test('prefetch follows just the aimed depth-three landing and works offline after it arrives', async ({
  page,
  context,
}) => {
  const files = await paused(page);
  await button(page, 'Show 3 draws').click();
  await expect(page.locator('.choice')).toHaveCount(259);
  const branch = choice(page, 'IJL');
  const target = await branch.getAttribute('data-target');
  await Promise.all([waitForLayer(page), branch.focus()]);
  await expect(page.locator('.path-preview')).toContainText('I → J → L');
  expect(await checkIndexedBoard(page)).toBe('3Z');
  await expect(enabledPosition(page)).toHaveValue('1');
  expect(files).toHaveLength(2);
  await context.setOffline(true);
  await branch.press('Enter');
  await expect(page.locator('#board')).toHaveAttribute('data-state', target!);
  await expect(enabledPosition(page)).toHaveValue(/^\d+$/);
  expect(await checkIndexedBoard(page)).toBe(target);
  expect(files).toHaveLength(2);
});

test('a bag hover and a click on the matching arrow share an unfinished slice', async ({
  page,
}) => {
  const files = await paused(page);
  const gate = Promise.withResolvers<void>();
  await page.route(bundles, async (route) => {
    await gate.promise;
    await route.continue();
  });
  try {
    const bundle = page.waitForRequest(bundles);
    await button(page, 'Play I').hover();
    await bundle;
    expect(await checkIndexedBoard(page)).toBe('3Z');
    await choice(page, 'I').click();
    await expect(page.locator('#board')).toHaveAttribute('data-state', '297X');
    // The game is local and never waits on the position number.
    await expect(button(page, 'Play')).toBeEnabled();
    await expect(page.locator('#ordinal')).toBeDisabled();
  } finally {
    gate.resolve();
  }
  await expect(enabledPosition(page)).toHaveValue('1');
  expect(await checkIndexedBoard(page)).toBe('297X');
  expect(files).toEqual([expect.stringContaining('/pages-'), expect.stringContaining('/layer-')]);
});

test('prefetching the next page leaves the original ordinal and history untouched', async ({
  page,
}) => {
  const files = await paused(page);
  const next = button(page, 'Next page');
  await Promise.all([waitForLayer(page), next.hover()]);
  await expect(enabledPosition(page)).toHaveValue('1');
  await expect(button(page, 'Previous inspected position')).toHaveCount(0);
  await next.click();
  await expect(enabledPosition(page)).toHaveValue('201');
  expect(await checkIndexedBoard(page)).not.toBe('3Z');
  await button(page, 'Previous inspected position').click();
  await expect(enabledPosition(page)).toHaveValue('1');
  expect(await checkIndexedBoard(page)).toBe('3Z');
  expect(files).toHaveLength(2);
});

test('clicking a position dot adopts the pending preview without fetching the slice twice', async ({
  page,
}) => {
  const files = await paused(page);
  const gate = Promise.withResolvers<void>();
  await page.route(bundles, async (route) => {
    await gate.promise;
    await route.continue();
  });
  const dots = page.locator('.shelf canvas');
  const bounds = (await dots.boundingBox())!;
  const position = { x: (1.5 * bounds.width) / 50, y: bounds.height / 8 };
  try {
    const started = page.waitForRequest(bundles);
    await dots.hover({ position });
    await started;
    await expect(page.locator('.hover-board')).toContainText('Position 2');
    await dots.click({ position });
    await expect(page.locator('#board')).toHaveAttribute('aria-busy', 'true');
    await expect(page.locator('.hover-board')).toHaveCount(0);
  } finally {
    gate.resolve();
  }
  await expect(enabledPosition(page)).toHaveValue('2');
  expect(await checkIndexedBoard(page)).not.toBe('3Z');
  expect(files).toHaveLength(2);
});

test('a persistent gateway failure gets just one retry when a click takes over a preview', async ({
  page,
}) => {
  const files = await paused(page);
  const gate = Promise.withResolvers<void>();
  await page.route(bundles, async (route) => {
    await gate.promise;
    await route.fulfill({ status: 503 });
  });
  const next = button(page, 'Next page');
  try {
    const started = page.waitForRequest(bundles);
    await next.hover();
    await started;
    await next.click();
    await expect(page.locator('#board')).toHaveAttribute('aria-busy', 'true');
  } finally {
    gate.resolve();
  }
  await expect(button(page, 'Retry')).toBeVisible();
  expect(files.filter((path) => path.includes('/layer-'))).toHaveLength(2);
  expect(await checkIndexedBoard(page)).toBe('3Z');
  await page.unroute(bundles);
  await button(page, 'Retry').click();
  await expect(enabledPosition(page)).toHaveValue('201');
  expect(await checkIndexedBoard(page)).not.toBe('3Z');
});

test('one deadline covers a preview adopted by a click, then Retry starts a fresh read', async ({
  page,
}) => {
  // The production suite also tests a real stalled connection. Here control
  // the exact moment the first layer times out, after the click has claimed it.
  const files = await paused(page);
  await page.evaluate(() => {
    let stalled = false;
    window.fetch = new Proxy(window.fetch, {
      async apply(request, receiver, args) {
        const response = await Reflect.apply(request, receiver, args);
        if (stalled || !response.url.includes('/atlas/layer-')) return response;
        stalled = true;
        await response.body?.cancel();
        return new Promise<Response>((_, reject) => {
          window.addEventListener(
            'expire-preview',
            () => reject(new DOMException('Deadline exceeded', 'TimeoutError')),
            { once: true },
          );
          document.documentElement.dataset.stalled = 'true';
        });
      },
    });
  });
  const next = button(page, 'Next page');
  await next.hover();
  await expect(page.locator('html')).toHaveAttribute('data-stalled', 'true');
  await next.click();
  await expect(page.locator('#board')).toHaveAttribute('aria-busy', 'true');
  await page.evaluate(() => window.dispatchEvent(new Event('expire-preview')));
  await expect(button(page, 'Retry')).toBeVisible();
  expect(await checkIndexedBoard(page)).toBe('3Z');
  expect(files.filter((path) => path.includes('/layer-'))).toHaveLength(1);
  await button(page, 'Retry').click();
  await expect(enabledPosition(page)).toHaveValue('201');
  await expect(button(page, 'Retry')).toHaveCount(0);
  expect(files.filter((path) => path.includes('/layer-'))).toHaveLength(2);
  expect(await checkIndexedBoard(page)).not.toBe('3Z');
});

test('a corrupt speculative response is silent and the selected destination is fetched again', async ({
  page,
}) => {
  const files = await paused(page);
  await page.route(bundles, (route) => route.fulfill({ status: 200, body: 'bad gzip' }), {
    times: 1,
  });
  const target = choice(page, 'I');
  const bad = page.waitForResponse(bundles, { timeout: 10_000 });
  await target.locator('circle').hover();
  expect((await bad).status()).toBe(200);
  await expect(button(page, 'Retry')).toHaveCount(0);
  await expect(enabledPosition(page)).toHaveValue('1');
  await target.click();
  await expect(page.locator('#board')).toHaveAttribute('data-state', '297X');
  await expect(enabledPosition(page)).toHaveValue('1');
  await expect(button(page, 'Retry')).toHaveCount(0);
  expect(files.filter((path) => path.includes('/layer-'))).toHaveLength(2);
  expect(await checkIndexedBoard(page)).toBe('297X');
});

test('replacing a slow hover discards its response and never selects the wrong board', async ({
  page,
}) => {
  const files = await paused(page);
  const gate = Promise.withResolvers<void>();
  await page.route(
    bundles,
    async (route) => {
      await gate.promise;
      await route.continue();
    },
    { times: 1 },
  );
  const target = choice(page, 'O');
  const id = await target.getAttribute('data-target');
  try {
    const first = page.waitForRequest(bundles);
    await choice(page, 'I').hover();
    await first;
    await Promise.all([waitForLayer(page), target.hover()]);
    await target.click();
    await expect(page.locator('#board')).toHaveAttribute('data-state', id!);
    await expect(enabledPosition(page)).toHaveValue('1');
  } finally {
    gate.resolve();
  }
  await page.unrouteAll({ behavior: 'wait' });
  expect(await checkIndexedBoard(page)).toBe(id);
  expect(new Set(files).size).toBe(4);
  expect(files).toHaveLength(4);
});

for (const connection of [
  { saveData: true, effectiveType: '4g' },
  { saveData: false, effectiveType: '3g' },
]) {
  test(`prefetch stays off with ${connection.saveData ? 'Save-Data' : 'a slow connection'} but clicks still work`, async ({
    page,
  }) => {
    const files = await paused(page, connection);
    await page.clock.install();
    await choice(page, 'I').focus();
    await expect(button(page, 'Play I')).toHaveAttribute('aria-pressed', 'true');
    await page.clock.fastForward(1000);
    expect(files).toEqual([]);
    await choice(page, 'I').press('Enter');
    await expect(page.locator('#board')).toHaveAttribute('data-state', '297X');
    await expect(enabledPosition(page)).toHaveValue('1');
    expect(await checkIndexedBoard(page)).toBe('297X');
    expect(files).toHaveLength(2);
  });
}
