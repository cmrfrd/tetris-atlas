import { expect, type Locator, type Page } from '@playwright/test';
import { projectPartition } from '../../../src/engine/network';
import { available } from '../../../src/engine/pieces';
import { stateFromId, stateId } from '../../../src/engine/state-id';
import { button, holdRequests, positionInput, test } from '../fixtures';
import { checkIndexedBoard, THREE_DRAWS } from '../board';
import {
  enableMotion,
  firstBag,
  freezeMotion,
  marker,
  neighborhood,
  openExplorer,
  openNetwork,
  start,
  trackGraphReads,
} from './support';

// Compare the painted cells and clear bands in board coordinates, independent of the camera.
function artwork(scope: Locator) {
  return scope
    .locator('.cutout')
    .evaluateAll((boards) =>
      boards.map((rect) =>
        [
          ...rect.parentElement!.querySelectorAll(
            'path[fill]:not([fill="none"]), [data-clear-row]',
          ),
        ].map((el) => [
          el.getAttribute('data-placed'),
          el.getAttribute('fill'),
          el.getAttribute('d'),
          el.getAttribute('data-clear-row'),
        ]),
      ),
    );
}

async function switchView(page: Page) {
  const toggle = page.locator('.view-switch');
  const label = (await toggle.getAttribute('aria-label'))!;
  await toggle.evaluate((el: HTMLButtonElement) => el.click());
  await expect(toggle).not.toHaveAttribute('aria-label', label);
  await page.clock.runFor(48);
}

async function settled(page: Page) {
  await expect(page.locator('.family-zoom > *, .network[data-flight]')).toHaveCount(0);
  await expect(page.locator('.atlas')).toHaveCSS('transform', 'none');
  await expect(page.locator('.atlas')).toHaveCSS('opacity', '1');
  await expect(page.locator('.detail, .surface:not([inert])').first()).toHaveCSS('opacity', '1');
}

test('the two miniatures share one unobstructed slot across views and draw depths', async ({
  page,
}) => {
  await openExplorer(page);
  const inset = page.locator('.detail + .overview-map');
  const preview = page.locator('.interactive-preview');
  await page.keyboard.press('Tab');
  await inset.focus();
  // The circular clip would cut off a focus ring outside the preview.
  await expect(inset).toBeFocused();
  expect(
    await inset.evaluate((el) => {
      const style = getComputedStyle(el);
      return (
        style.outlineStyle !== 'none' &&
        parseFloat(style.outlineWidth) + parseFloat(style.outlineOffset) <= 0
      );
    }),
  ).toBe(true);
  for (const [width, height] of [
    [1440, 900],
    [1024, 740],
    [390, 844],
    [320, 568],
    [568, 320],
  ] as const) {
    await page.setViewportSize({ width, height });
    await expect(inset).toBeVisible();
    const box = (await inset.boundingBox())!;
    expect(box.width).toBeCloseTo(box.height, 2);
    expect(box.width).toBeGreaterThanOrEqual(44);
    const toggle = (await page.locator('.view-switch').boundingBox())!;
    expect(box.x).toBe(toggle.x);
    expect(box.y).toBeGreaterThan(toggle.y + toggle.height);
    const heading = (await page.locator('.bag .control-label').boundingBox())!;
    expect(heading.x).toBeGreaterThanOrEqual(box.x + box.width);
    await button(page, 'Show 3 draws').click();
    await expect(page.locator('.choice')).toHaveCount(THREE_DRAWS.emptyBoardStates);
    expect(await inset.boundingBox()).toEqual(box);
    await inset.click();
    await expect(preview).toBeVisible();
    expect(await preview.boundingBox()).toEqual(box);
    await preview.click();
    await expect(page.locator('.choice')).toHaveCount(THREE_DRAWS.emptyBoardStates);
    expect(await inset.boundingBox()).toEqual(box);
    await button(page, 'Show 1 draw').click();
  }
});

test('the Interactive miniature follows a full bag and opens the same pre-clear landings', async ({
  page,
}) => {
  await openNetwork(page);
  const preview = button(page, 'Interactive').locator('.interactive-preview');
  const reads = trackGraphReads(page);
  await expect(preview).toHaveAttribute('aria-hidden', 'true');
  await expect(preview.locator('[data-placed]')).toHaveCount(7);
  await button(page, 'Play Z').hover();
  await expect(preview.locator('[data-selected] [data-placed]')).toHaveAttribute(
    'data-placed',
    'Z',
  );
  await preview.hover();
  await expect(page.getByRole('tooltip')).toContainText('Explore the current board');
  await page.mouse.move(1, 1);
  for (const { piece, columns, remaining } of firstBag) {
    await page.keyboard.press(piece);
    const id = stateId({ board: Uint32Array.from(columns), remaining });
    await expect(marker(page)).toHaveAttribute('data-state', id);
    const pieces = await preview
      .locator('[data-placed]')
      .evaluateAll((nodes) => nodes.map((el) => el.getAttribute('data-placed')));
    expect(pieces).toEqual(available(remaining));
    if (pieces.length === 1) {
      await expect(preview.locator('[data-clear-row]')).toHaveCount(1);
      const painted = await artwork(preview);
      expect(reads).toEqual([]);
      await preview.click();
      await expect(preview).toHaveCount(0);
      await expect(neighborhood(page)).toHaveAttribute('data-state', id);
      await expect(page.locator('.choice')).toHaveCount(1);
      expect(await artwork(neighborhood(page))).toEqual(painted);
      expect(await checkIndexedBoard(page)).toBe(id);
      await button(page, 'Network view').click();
    }
  }
  await expect(preview.locator('[data-placed]')).toHaveCount(7);
  await button(page, 'Interactive').press('Enter');
  await expect(page.locator('.choice')).toHaveCount(7);
  await expect(neighborhood(page)).toHaveAttribute('data-state', '10A88TBZ');
});

test('each network arrow opens into the matching landing and reverses on the same camera', async ({
  page,
}) => {
  await openNetwork(page);
  await button(page, 'Zoom in').click();
  const world = page.locator('.atlas > g');
  const transform = (await world.getAttribute('transform'))!;
  const moves = await page
    .locator('.outgoing [data-to]')
    .evaluateAll((nodes) =>
      nodes.map((el) => [
        el.getAttribute('data-piece'),
        el.getAttribute('data-to'),
        el.querySelector('.arrow')!.getAttribute('fill'),
      ]),
    );
  await freezeMotion(page);
  const layer = page.locator('.family-zoom');
  await expect(layer).toHaveAttribute('aria-hidden', 'true');
  for (const direction of ['in', 'out']) {
    await switchView(page);
    const thumbnail = page.locator(
      direction === 'in' ? '.detail + .overview-map' : '.interactive-preview',
    );
    await expect(thumbnail).toHaveCSS('opacity', '1');
    await expect(thumbnail).toHaveCSS('visibility', 'visible');
    await page.clock.runFor(128);
    await expect(page.locator('.network')).toHaveAttribute('data-flight', direction);
    await expect(layer).toHaveAttribute('data-state', start);
    await expect(layer).toHaveAttribute('data-group', '126');
    await expect(page.locator('.atlas .outgoing')).toHaveCSS('opacity', '0');
    const moving = await layer
      .locator('[data-draw]')
      .evaluateAll((nodes) =>
        nodes.map((el) => [
          el.getAttribute('data-draw'),
          el.getAttribute('data-to'),
          el.getAttribute('fill'),
        ]),
      );
    expect(moving).toEqual(moves);
    expect(await layer.locator('.zoom-labels .badge').allTextContents()).toEqual(
      moves.map(([p]) => p),
    );
    await expect(layer.locator('.zoom-labels .badge')).toHaveCount(7);
    await expect(layer.locator('.zoom-labels .badge').first()).toHaveCSS('opacity', '1');
    await expect(layer.locator('[tabindex="0"]')).toHaveCount(0);
    await expect(page.locator('#board')).toHaveAttribute('data-state', start);
    await page.clock.runFor(400);
    await settled(page);
    await expect(world).toHaveAttribute('transform', transform);
    if (direction === 'in') {
      expect(await checkIndexedBoard(page)).toBe(start);
      await expect(page.locator('.choice')).toHaveCount(7);
    } else {
      await expect(marker(page)).toBeVisible();
      await expect(neighborhood(page)).toHaveCount(0);
    }
  }
});

test('a paused mid-drop marker connects at its precise position in both directions', async ({
  page,
}) => {
  await openNetwork(page);
  for (let i = 0; i < 4; i++) await button(page, 'Zoom in').click();
  const center = (selector: string) =>
    page.locator(selector).evaluate((element: SVGGraphicsElement) => {
      const { e, f } = element.getScreenCTM()!;
      return { x: e, y: f };
    });
  const gap = (a: { x: number; y: number }, b: typeof a) => Math.hypot(a.x - b.x, a.y - b.y);
  const home = await center('.atlas .marker');
  await freezeMotion(page);
  const activate = (label: string) =>
    button(page, label).evaluate((el: HTMLButtonElement) => el.click());
  await activate('Play');
  await page.clock.runFor(208);
  await activate('Pause');
  const paused = await center('.atlas .marker');
  expect(gap(home, paused)).toBeGreaterThan(40);
  await activate('Interactive');
  await expect(page.locator('.network')).toHaveAttribute('data-flight', 'in');
  const pin = '.family-zoom .zoom-pin .pin';
  expect(gap(await center(pin), paused)).toBeLessThan(2);
  await page.clock.runFor(450);
  await settled(page);
  await switchView(page);
  await page.clock.runFor(296);
  expect(gap(await center(pin), paused)).toBeLessThan(4);
  await page.clock.runFor(140);
  await settled(page);
  expect(gap(await center('.atlas .marker'), paused)).toBeLessThan(1);
  await expect(marker(page)).toHaveAttribute('data-state', start);
});

test('close-up boards and curves stay visible until their landing previews take over', async ({
  page,
}) => {
  await openNetwork(page);
  for (let i = 0; i < 5; i++) await button(page, 'Zoom in').click();
  const tiles = (layer: string) =>
    page
      .locator(layer + ' .endpoint [data-placed]')
      .evaluateAll((nodes) =>
        nodes.map((p) => [p.getAttribute('data-placed'), p.getAttribute('d')]),
      );
  const boards = await tiles('.atlas');
  expect(boards).toHaveLength(7);

  await freezeMotion(page);
  await switchView(page);
  const overlay = page.locator('.family-zoom');
  await expect(overlay).toHaveAttribute('data-detail', 'boards');
  expect(await tiles('.family-zoom')).toEqual(boards);
  await expect(overlay.locator('.endpoint circle').first()).toHaveCSS('opacity', '0');
  const path = overlay.locator('[data-draw=I]');
  const curve = (await path.getAttribute('d'))!;
  expect(curve.split('L').length).toBeGreaterThan(7);
  await page.clock.runFor(270);
  await expect(path).toHaveAttribute('d', /H.*V/);
  await page.clock.runFor(240);
  await settled(page);
  expect(await checkIndexedBoard(page)).toBe(start);
});

test('the transition waits for the first layout even with a real browser clock', async ({
  page,
}) => {
  await openNetwork(page);
  await enableMotion(page);
  // A controlled clock allows a React commit between frames. On a fast display
  // the first frame callback can instead arrive before the board is mounted.
  const phases = await page.evaluate(async () => {
    const host = document.querySelector<HTMLElement>('.network')!;
    const button = host.querySelector<HTMLButtonElement>('.view-switch')!;
    const next = () => new Promise<number>((resolve) => requestAnimationFrame(resolve));
    const results = [];
    for (let i = 0; i < 4; i++) {
      const start = await next();
      button.click();
      const frames = [];
      let now = start;
      do {
        now = await next();
        if (host.querySelector('.family-zoom [data-draw]')) {
          frames.push(host.dataset.flight);
        } else if (frames.length) break;
      } while (now - start < 2500);
      results.push({ direction: frames[0], elapsed: now - start });
    }
    return results;
  });
  expect(phases.map(({ direction }) => direction)).toEqual(['in', 'out', 'in', 'out']);
  for (const { elapsed } of phases) expect(elapsed).toBeGreaterThan(250);
  await settled(page);
});

test('a deep phone view keeps its outer draws through the fade and has no leftover targets', async ({
  page,
}) => {
  await page.setViewportSize({ width: 390, height: 844 });
  await page.emulateMedia({ colorScheme: 'dark' });
  await openExplorer(page);
  await button(page, 'Show 3 draws').click();
  await expect(page.locator('.choice')).toHaveCount(THREE_DRAWS.emptyBoardStates);
  await freezeMotion(page);
  await switchView(page);
  const overlay = page.locator('.family-zoom');
  await expect(overlay.locator('.choice')).toHaveCount(42 + 195);
  await expect(overlay.locator('[data-draw]')).toHaveCount(7);
  await expect(overlay.getByRole('button')).toHaveCount(0);
  await page.clock.runFor(480);
  await settled(page);
  await switchView(page);
  await expect(overlay.locator('[data-draw]')).toHaveCount(7);
  await page.clock.runFor(480);
  await settled(page);
  await expect(page.locator('.choice')).toHaveCount(THREE_DRAWS.emptyBoardStates);
  await expect(page.locator('.choice[tabindex="0"]')).toHaveCount(1);
  await expect(button(page, 'Show 3 draws')).toHaveAttribute('aria-pressed', 'true');
});

test('reduced motion, interruptions and repeated switches always settle on the latest view', async ({
  page,
}) => {
  await openNetwork(page);
  await settled(page);
  await marker(page).click();
  await expect(neighborhood(page)).toBeVisible();
  await settled(page);
  await freezeMotion(page);
  for (const event of ['pointerdown', 'wheel', 'resize', 'keydown']) {
    await switchView(page);
    await expect(page.locator('.network[data-flight]')).toHaveCount(1);
    if (event === 'keydown') await page.keyboard.press('Shift');
    else if (event === 'pointerdown') await page.mouse.click(1, 1);
    else if (event === 'resize') await page.setViewportSize({ width: 1172, height: 776 });
    else await page.mouse.wheel(0, 100);
    await page.clock.runFor(48);
    await settled(page);
  }
  await switchView(page);
  await switchView(page);
  await switchView(page);
  await page.emulateMedia({ reducedMotion: 'reduce' });
  await page.clock.runFor(500);
  await settled(page);
  await expect(neighborhood(page)).toHaveCount(0);
  await expect(marker(page)).toHaveAttribute('data-state', start);
  await button(page, 'Interactive').click();
  await expect(neighborhood(page)).toBeVisible();
  await settled(page);
});

test('hover, bag preview and focus trace the exact pieces on the inset without playing them', async ({
  page,
}) => {
  await openExplorer(page);
  const route = page.locator('.overview-map .preview-route');
  await expect(route).toHaveCount(0);
  await button(page, 'Play Z').hover();
  await expect(route).toHaveAttribute('data-route', 'Z');
  await page.locator('.choice[data-path="J"]').hover();
  await expect(route).toHaveAttribute('data-route', 'J');
  await page.mouse.move(1, 1);
  await expect(route).toHaveCount(0);
  await button(page, 'Show 3 draws').click();
  await button(page, 'Merge paths').click();
  const destinations = new Set<string>();
  for (const code of ['IOS', 'ISO']) {
    await page.locator(`.choice[data-path="${code}"]`).focus();
    await expect(route).toHaveAttribute('data-route', code);
    const steps = await route
      .locator('g')
      .evaluateAll((steps) =>
        steps.map((step) => [
          step.getAttribute('data-piece'),
          Number(step.getAttribute('data-to')),
        ]),
      );
    for (const [i, piece] of [...code].entries()) {
      const path = code.slice(0, i + 1);
      const id = (await page.locator(`.choice[data-path="${path}"]`).getAttribute('data-target'))!;
      expect(steps[i]).toEqual([piece, projectPartition(stateFromId(id)!)]);
      if (path === code) destinations.add(id);
    }
    expect(await checkIndexedBoard(page)).toBe(start);
  }
  expect([...destinations]).toEqual(['KPKFR']);
  await page.keyboard.press('Tab');
  await expect(route).toHaveCount(0);
});

test(
  'a remote family opens only on confirmation and survives both view switches offline',
  {
    tag: '@indexed',
  },
  async ({ page, context }) => {
    await openNetwork(page);
    const target = page.locator('.web [data-node="634"] .hit');
    await expect(target).toBeVisible();
    await freezeMotion(page);
    await holdRequests(page, '**/atlas/layer-*', 'next', async (started) => {
      await target.dispatchEvent('click');
      await started;
      await expect(page.locator('#board')).toHaveAttribute('aria-busy', 'true');
      await expect(page.locator('.loading[role=status]')).toContainText('Opening position');
      await expect(marker(page)).toHaveAttribute('data-state', start);
      await expect(page.locator('.surface')).not.toHaveAttribute('inert');
      await settled(page);
    });
    await expect(neighborhood(page)).toHaveAttribute('data-state', '9CQZ');
    await page.clock.runFor(180);
    await expect(page.locator('.family-zoom')).toHaveAttribute('data-group', '634');
    await expect(page.locator('.family-zoom')).toHaveAttribute('data-state', '9CQZ');
    await page.clock.runFor(480);
    await settled(page);
    await expect(positionInput(page)).toHaveValue('1');
    await context.setOffline(true);
    const reads = trackGraphReads(page);
    await switchView(page);
    await page.clock.runFor(420);
    await expect(marker(page)).toHaveAttribute('data-state', '9CQZ');
    const preview = page.locator('.interactive-preview');
    const painted = await artwork(preview);
    await preview.click();
    await page.clock.runFor(420);
    expect(await checkIndexedBoard(page)).toBe('9CQZ');
    expect(await artwork(neighborhood(page))).toEqual(painted);
    await expect(positionInput(page)).toHaveValue('1');
    // The returning map under the still pointer must not swallow Escape.
    await expect(page.getByRole('tooltip')).toHaveCount(0);
    await page.keyboard.press('Escape');
    await expect(marker(page)).toHaveAttribute('data-state', start);
    await settled(page);
    expect(reads).toEqual([]);
  },
);

test(
  'a rejected family load keeps the map in place until a successful retry',
  {
    tag: '@indexed',
  },
  async ({ page }) => {
    await openNetwork(page);
    await page.route('**/atlas/layer-*', (route) => route.fulfill({ status: 200, body: 'bad' }), {
      times: 1,
    });
    await page.locator('.web [data-node="634"] .hit').dispatchEvent('click');
    const retry = button(page, 'Retry');
    await expect(retry).toBeVisible();
    await expect(marker(page)).toHaveAttribute('data-state', start);
    await expect(neighborhood(page)).toHaveCount(0);
    await settled(page);
    await retry.click();
    await expect(neighborhood(page)).toHaveAttribute('data-state', '9CQZ');
    expect(await checkIndexedBoard(page)).toBe('9CQZ');
    await expect(retry).toHaveCount(0);
  },
);

test('wheel gestures connect the marker and board only at the zoom limits', async ({ page }) => {
  await openNetwork(page);
  const pin = marker(page);
  const camera = page.locator('.atlas > g');
  const before = (await camera.getAttribute('transform'))!;
  await pin.hover();
  await page.mouse.wheel(0, -160);
  await expect(camera).not.toHaveAttribute('transform', before);
  await expect(neighborhood(page)).toHaveCount(0);
  await pin.hover();
  await page.mouse.wheel(0, -4000);
  await expect(neighborhood(page)).toHaveAttribute('data-state', start);
  await neighborhood(page).hover();
  await page.mouse.wheel(0, 1400);
  await expect(neighborhood(page)).toHaveCount(0);
  await expect(marker(page)).toHaveAttribute('data-state', start);
});
