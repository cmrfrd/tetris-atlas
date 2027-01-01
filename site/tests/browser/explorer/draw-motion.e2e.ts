import { expect, type Locator, type Page } from '@playwright/test';
import { button, holdRequests, positionInput, test } from '../fixtures';
import { checkIndexedBoard, THREE_DRAWS } from '../board';
import { BEAT, LAND } from '../../../src/ui/timeline';
import {
  freezeMotion,
  marker,
  neighborhood,
  openExplorer,
  openMerged,
  start,
  standalone,
} from './support';

// The first frame establishes time zero. Stop on the frame that finishes
// a no-clear drop, before a fast worker can advance the inspector animation.
const FRAME_MS = 16;
const DROP_END = (1 + Math.ceil((LAND + BEAT.rest) / FRAME_MS)) * FRAME_MS;

const motion = (page: Page) => page.locator('.draw-motion');
const center = (page: Page) => neighborhood(page).locator('.center-board');
const target = (page: Page, id: string) =>
  neighborhood(page).locator(`.choice[data-target="${id}"] .landing`);
const point = (locator: Locator) =>
  locator.evaluate((el: SVGGraphicsElement) => {
    const { e, f } = el.getScreenCTM()!;
    return { x: e, y: f };
  });
function distance(a: { x: number; y: number }, b: typeof a) {
  return Math.hypot(a.x - b.x, a.y - b.y);
}

async function finished(page: Page, state: string) {
  await expect(motion(page)).toHaveCount(0);
  await expect(center(page)).toBeVisible();
  await expect(page.locator('[data-in-transit], .departed')).toHaveCount(0);
  await expect(neighborhood(page)).not.toHaveAttribute('data-arriving');
  const group = page.locator('.successors');
  await expect(group).not.toHaveAttribute('transform');
  await expect(group).toHaveCSS('opacity', '1');
  await expect(group).not.toHaveCSS('pointer-events', 'none');
  await expect(neighborhood(page)).toHaveAttribute('data-state', state);
  await expect(page.locator('#board')).toHaveAttribute('data-state', state);
  await expect(marker(page)).toHaveAttribute('data-state', state);
}

test('a draw starts at the exact landing, travels to the center, then reveals the next choices', async ({
  page,
}) => {
  await openExplorer(page);
  const landing = target(page, '99Z');
  const from = await point(landing);
  const to = await point(center(page));
  const travel = distance(from, to);
  expect(travel).toBeGreaterThan(80);
  await freezeMotion(page);
  await landing.dispatchEvent('click');
  await expect(neighborhood(page)).toHaveAttribute('data-state', start);
  await expect(motion(page)).toHaveCount(0);
  await page.clock.runFor(DROP_END);
  const card = motion(page).locator('.arrival');
  await expect(motion(page)).toHaveAttribute('data-order', 'J');
  await expect(motion(page)).toHaveAttribute('data-to', '99Z');
  await expect(motion(page)).toHaveAttribute('aria-hidden', 'true');
  await expect(motion(page).locator('[tabindex]')).toHaveCount(0);
  expect(distance(await point(card), from)).toBeLessThan(1);
  await expect(motion(page).locator('.departure [data-placed]')).toHaveAttribute(
    'data-placed',
    'J',
  );
  await expect(page.locator('.successors')).toHaveCSS('opacity', '0');
  await expect(page.locator('.successors')).toHaveCSS('pointer-events', 'none');
  let previous = travel;
  for (const ms of [64, 80, 64, 80]) {
    await page.clock.runFor(ms);
    const now = await point(card);
    expect(distance(now, to)).toBeLessThan(previous);
    expect(distance(now, from) + distance(now, to)).toBeCloseTo(travel, 1);
    previous = distance(now, to);
    expect(distance(await point(page.locator('.successors')), now)).toBeLessThan(1);
  }
  expect(previous).toBeLessThan(1);
  await page.clock.runFor(80);
  await finished(page, '99Z');
  expect(distance(await point(center(page)), to)).toBeLessThan(1);
  await expect(neighborhood(page).locator('.choice')).toHaveCount(6);
});

test('shared destinations animate the chosen incoming moves and never change undo', async ({
  page,
}) => {
  await openMerged(page);
  await freezeMotion(page);
  for (const [code, via] of [
    ['ISO', 'KPH7S'],
    ['IOS', '2BFW'],
  ] as const) {
    const shared = target(page, 'KPKFR');
    const from = await point(shared);
    await shared.dispatchEvent('click');
    await expect(page.locator('.path-picker')).toBeVisible();
    await expect(motion(page)).toHaveCount(0);
    await page
      .locator(`.path-options [data-route="${code}"]`)
      .evaluate((row: HTMLButtonElement) => row.click());
    await expect(motion(page)).toHaveAttribute('data-order', code);
    expect(
      await motion(page)
        .locator('[data-via]')
        .evaluateAll((paths) =>
          paths.map((p) => [p.getAttribute('data-via'), p.getAttribute('data-target')]),
        ),
    ).toEqual([
      ['I', '297X'],
      [code[1], via],
      [code[2], 'KPKFR'],
    ]);
    // Only the segment being traversed carries the marker.
    const trace = motion(page).locator('.trace');
    await page.clock.runFor(48);
    await expect(trace.nth(0)).toHaveCSS('opacity', '1');
    await expect(trace.nth(1)).toHaveCSS('opacity', '0');
    expect(distance(from, await point(motion(page).locator('.arrival')))).toBeLessThan(1);
    await page.clock.runFor(80);
    await expect(trace.nth(0)).toHaveCSS('opacity', '0');
    await expect(trace.nth(1)).toHaveCSS('opacity', '1');
    await expect(trace.nth(2)).toHaveCSS('opacity', '0');
    expect(
      await trace.nth(1).evaluate((g) => parseFloat(getComputedStyle(g).strokeDashoffset)),
    ).toBeLessThan(0);
    await page.clock.runFor(480);
    await finished(page, 'KPKFR');
    for (const [index, state] of [via, '297X', start].entries()) {
      const previous = await neighborhood(page).getAttribute('data-state');
      const origin = await point(center(page));
      await button(page, 'Back one piece').evaluate((el: HTMLButtonElement) => el.click());
      await expect(motion(page)).toHaveAttribute('data-direction', 'back');
      await expect(motion(page)).toHaveAttribute('data-order', code[2 - index]!);
      await expect(motion(page)).toHaveAttribute('data-to', state);
      const card = motion(page).locator('.arrival');
      await expect(card).toHaveAttribute('data-state', previous!);
      expect(distance(await point(card), origin)).toBeLessThan(1);
      await page.clock.runFor(304);
      const end = await point(card);
      expect(distance(end, origin)).toBeGreaterThan(10);
      await page.clock.runFor(48);
      await finished(page, state);
      expect(distance(end, await point(target(page, previous!)))).toBeLessThan(2);
    }
  }
});

// Sample the actual SVG transforms in screen space. A shared state has only
// one visible owner during the handoff, even when its first draw order changes.
async function landings(page: Page, grouped: boolean) {
  return neighborhood(page)
    .locator('.choice')
    .evaluateAll(
      (elements, grouped) =>
        Object.fromEntries(
          elements.map((el) => {
            const tile = el.querySelector<SVGGElement>('.landing')!;
            const { e: x, f: y } = tile.getScreenCTM()!;
            return [el.getAttribute(grouped ? 'data-target' : 'data-path')!, { x, y }];
          }),
        ),
      grouped,
    );
}

async function movingTiles(page: Page, grouped: boolean) {
  return motion(page).evaluate((scene, grouped) => {
    const box = scene.getBoundingClientRect();
    const tiles = Array.from(scene.querySelectorAll<SVGGElement>('.kept'));
    return tiles.map((tile) => {
      const { e: x, f: y } = tile.getScreenCTM()!;
      const { state, from, path } = tile.dataset;
      if (x < box.left || x > box.right || y < box.top || y > box.bottom)
        throw Error('Offscreen ' + state);
      const visible = [...tile.children].some((symbol) => {
        const style = getComputedStyle(symbol);
        return (
          style.visibility === 'visible' && style.display !== 'none' && Number(style.opacity) === 1
        );
      });
      if (!visible || Number(getComputedStyle(tile).opacity) !== 1) throw Error('Faded ' + state);
      return { x, y, state, oldKey: grouped ? state! : from!, newKey: grouped ? state! : path! };
    });
  }, grouped);
}

for (const grouped of [true, false]) {
  test(`shared ${grouped ? 'states' : 'prefixes'} stay visible and return to the same landing on Back`, async ({
    page,
  }) => {
    if (grouped) await openMerged(page);
    else {
      await openExplorer(page);
      await button(page, 'Show 3 draws').click();
      await button(page, 'Merge paths').click();
      await expect(neighborhood(page).locator('.choice')).toHaveCount(THREE_DRAWS.fullBagPaths);
    }
    const before = await landings(page, grouped);
    await freezeMotion(page);
    await page.keyboard.press('I');
    await page.clock.runFor(222);
    await expect(motion(page)).toHaveAttribute('data-to', '297X');
    const count = grouped ? 32 : 36;
    const tiles = motion(page).locator('.kept');
    await expect(tiles).toHaveCount(count);
    await expect(motion(page).locator('.travel-links line')).toHaveCount(36);
    const first = await movingTiles(page, grouped);
    expect(new Set(first.map((t) => t.oldKey)).size).toBe(count);
    expect(new Set(first.map((t) => t.newKey)).size).toBe(count);
    expect(first.filter((t) => t.state === 'KPKFR')).toHaveLength(grouped ? 1 : 2);
    expect(Math.max(...first.map((t) => distance(t, before[t.oldKey]!)))).toBeLessThan(1);
    const ids = first.map((t) => t.state);
    const tileCount = await page
      .locator('[data-in-transit] > .landing')
      .evaluateAll(
        (list) => list.filter((t) => getComputedStyle(t).visibility === 'hidden').length,
      );
    expect(tileCount).toBe(2 * count + 1);
    // The first snapshot and both end frames must hand over the same pixels.
    const checkFrame = async () => {
      const locations = await movingTiles(page, grouped);
      expect(locations.map((t) => t.state)).toEqual(ids);
      return locations;
    };
    for (let i = 0; i < 8; i++) {
      await page.clock.runFor(32);
      await checkFrame();
    }
    await page.clock.runFor(40);
    const last = await checkFrame();
    await page.clock.runFor(80);
    await finished(page, '297X');
    const after = await landings(page, grouped);
    expect(Math.max(...last.map((t) => distance(t, after[t.newKey]!)))).toBeLessThan(1);
    await page.keyboard.press('ArrowLeft');
    await expect(motion(page)).toHaveAttribute('data-direction', 'back');
    await expect(motion(page)).toHaveAttribute('data-to', start);
    const backwards = await checkFrame();
    expect(Math.max(...backwards.map((t) => distance(t, after[t.newKey]!)))).toBeLessThan(1);
    for (let i = 0; i < 9; i++) {
      await page.clock.runFor(32);
      await checkFrame();
    }
    await page.clock.runFor(24);
    const restored = await checkFrame();
    expect(Math.max(...restored.map((t) => distance(t, before[t.oldKey]!)))).toBeLessThan(1);
    await page.clock.runFor(64);
    await finished(page, start);
    expect(await landings(page, grouped)).toEqual(before);
  });
}

test('Back partway through a draw reverses the displayed frame without flashing the next wheel', async ({
  page,
}) => {
  await openMerged(page);
  await freezeMotion(page);
  for (const keyboard of [false, true]) {
    await page.keyboard.press('I');
    await page.clock.runFor(220);
    await expect(motion(page)).toHaveAttribute('data-to', '297X');
    await page.clock.runFor(144);
    const card = motion(page).locator('.arrival');
    const forward = await point(card);
    const before = await movingTiles(page, true);
    expect(distance(forward, await point(center(page)))).toBeGreaterThan(5);
    if (keyboard) await page.keyboard.press('ArrowLeft');
    else {
      const back = button(page, 'Back one piece');
      await back.dispatchEvent('pointerdown');
      await expect(motion(page)).toHaveAttribute('data-direction', 'forward');
      await back.dispatchEvent('click');
    }
    await expect(motion(page)).toHaveAttribute('data-direction', 'back');
    await expect(motion(page)).toHaveAttribute('data-to', start);
    expect(distance(await point(card), forward)).toBeLessThan(1);
    const after = await movingTiles(page, true);
    expect(after.map((t) => t.state)).toEqual(before.map((t) => t.state));
    expect(Math.max(...before.map((tile, i) => distance(tile, after[i]!)))).toBeLessThan(1);
    await page.clock.runFor(80);
    expect(distance(await point(card), await point(center(page)))).toBeGreaterThan(
      distance(forward, await point(center(page))),
    );
    await page.clock.runFor(120);
    await finished(page, start);
  }
});

test('a zoomed draw recenters from the actual screen point and a camera gesture finishes it', async ({
  page,
}) => {
  await openExplorer(page);
  await button(page, 'Zoom in').click();
  const world = neighborhood(page).locator(':scope > g');
  await expect(world).toHaveAttribute('transform', /scale\(1.5\)/);
  const from = await point(target(page, '99Z'));
  await freezeMotion(page);
  await page.keyboard.press('J');
  await page.clock.runFor(DROP_END);
  await expect(motion(page)).toHaveCount(1);
  expect(distance(await point(motion(page).locator('.arrival')), from)).toBeLessThan(1);
  await expect(world).toHaveAttribute('transform', 'translate(0,0) scale(1)');
  await button(page, 'Zoom in').dispatchEvent('pointerdown');
  await finished(page, '99Z');
  await button(page, 'Zoom in').evaluate((el: HTMLButtonElement) => el.click());
  await page.clock.runFor(640);
  await expect(world).toHaveAttribute('transform', /scale\(1.5\)/);
  await finished(page, '99Z');
});

test('a second command, a resize, a view switch and reduced motion never leave stale artwork', async ({
  page,
}) => {
  await openExplorer(page);
  await freezeMotion(page);
  const step = async (piece: string) => {
    await page.keyboard.press(piece);
    await page.clock.runFor(260);
    await expect(motion(page)).toHaveAttribute('data-order', piece);
  };
  await step('I');
  await step('S');
  await page.setViewportSize({ width: 760, height: 650 });
  await page.clock.runFor(60);
  await finished(page, 'KPH7S');
  await step('J');
  await button(page, 'Network view').evaluate((el: HTMLButtonElement) => el.click());
  await page.clock.runFor(520);
  await expect(neighborhood(page)).toHaveCount(0);
  await expect(motion(page)).toHaveCount(0);
  await expect(marker(page)).toHaveAttribute('data-state', '4MKPH5S');
  await button(page, 'Interactive').evaluate((el: HTMLButtonElement) => el.click());
  await page.clock.runFor(500);
  await finished(page, '4MKPH5S');
  await step('O');
  await page.emulateMedia({ reducedMotion: 'reduce' });
  await page.clock.runFor(32);
  await finished(page, '4MKPKDR');
  await page.keyboard.press('L');
  await finished(page, 'D74MKPKCR');
});

test('the expanded tree follows the chosen prefix and the final clear becomes the new root', async ({
  page,
}) => {
  await openExplorer(page);
  for (const piece of 'ISJO') await button(page, 'Play ' + piece).click();
  await button(page, 'Show 3 draws').click();
  await button(page, 'Merge paths').click();
  const choice = page.locator('.choice[data-path=LTZ]');
  await expect(choice.locator('[data-clear-row]')).toHaveCount(1);
  const from = await point(choice.locator('.landing'));
  await freezeMotion(page);
  await choice.focus();
  await page.keyboard.press('Enter');
  await expect(motion(page)).toHaveAttribute('data-order', 'LTZ');
  expect(distance(await point(motion(page).locator('.arrival')), from)).toBeLessThan(1);
  await expect(motion(page).locator('.departure [data-clear-row]')).toHaveCount(1);
  await page.clock.runFor(560);
  await finished(page, '10A88TBZ');
  await expect(page.locator('.center-board [data-clear-row]')).toHaveCount(0);
  await expect(page.locator('.bag-name')).toHaveText('I J L O S T Z');
  if (!standalone) expect(await checkIndexedBoard(page)).toBe('10A88TBZ');
});

const keptTransforms = (page: Page) =>
  motion(page)
    .locator('.kept')
    .evaluateAll((tiles) => tiles.map((tile) => tile.getAttribute('transform')));

async function openVisit(page: Page) {
  await openMerged(page);
  await expect(positionInput(page)).toBeEnabled();
  await button(page, 'Find by State ID').click();
  await page.getByRole('textbox', { name: 'State ID' }).fill('4MKPH5S');
  await button(page, 'Find').click();
  await expect(neighborhood(page)).toHaveAttribute('data-state', '4MKPH5S');
  await expect(target(page, '6KNXPKPKC8')).toHaveCount(1);
}

test(
  'Back before or during an indexed draw never flashes a partial or settled child',
  { tag: '@indexed' },
  async ({ page }) => {
    await openVisit(page);
    await button(page, 'Zoom in').click();
    const world = neighborhood(page).locator(':scope > g');
    await expect(world).toHaveAttribute('transform', /scale\(1.5\)/);
    await freezeMotion(page);
    // Hold only the worker's next rings. The indexed destination is already confirmed.
    const held = await page.evaluateHandle(() => {
      const send = Worker.prototype.postMessage;
      const queue: (() => void)[] = [];
      Worker.prototype.postMessage = function (message) {
        if (message.type === 'expand') queue.push(() => send.call(this, message));
        else send.call(this, message);
      };
      return { queue, release: () => queue.splice(0).forEach((send) => send()) };
    });
    const follow = async (id: string) => {
      await target(page, id).dispatchEvent('click');
      await expect(motion(page)).toHaveAttribute('data-direction', 'forward');
      await expect.poll(() => held.evaluate(({ queue }) => queue.length)).toBe(1);
    };
    const back = () => button(page, 'Previous inspected position').dispatchEvent('click');
    const prior = await landings(page, true);
    await follow('D74MKPH4S');
    const status = page.locator('.depth-status');
    await expect(status).toHaveText('Tracing draws…');
    const delay = await status.evaluate((el) => parseFloat(getComputedStyle(el).animationDelay));
    expect(delay).toBeGreaterThan(0);
    await page.clock.runFor(112);
    await expect(motion(page).locator('.arrival')).toHaveCount(0);
    await expect(page.locator('.successors')).toHaveCSS('opacity', '0');
    await expect(motion(page).locator('.former-choice')).toHaveCount(Object.keys(prior).length);
    await back();
    await finished(page, '4MKPH5S');
    await expect(world).toHaveAttribute('transform', /scale\(1.5\)/);
    await held.evaluate(({ release }) => release());
    await page.clock.runFor(80);
    expect(await landings(page, true)).toEqual(prior);

    // A second branch after Back must keep the same parent ready to return to.
    for (const id of ['D74MKPH4S', '4MKV15H']) {
      await follow(id);
      await held.evaluate(({ release }) => release());
      await expect(motion(page)).toHaveAttribute('data-to', id);
      await expect(neighborhood(page).locator('.choice[data-paths="6"]')).toHaveCount(1);
      await page.clock.runFor(128);
      const card = motion(page).locator('.arrival');
      const from = await point(card);
      const moving = await keptTransforms(page);
      expect(moving).toHaveLength(6);
      await back();
      await expect(motion(page)).toHaveAttribute('data-direction', 'back');
      await expect(motion(page)).toHaveAttribute('data-to', '4MKPH5S');
      expect(await held.evaluate(({ queue }) => queue.length)).toBe(0);
      expect(distance(await point(card), from)).toBeLessThan(1);
      expect(await keptTransforms(page)).toEqual(moving);
      await page.clock.runFor(160);
      await finished(page, '4MKPH5S');
      expect(await landings(page, true)).toEqual(prior);
    }
  },
);

test(
  'indexed paths wait for confirmation and a canceled visit never moves the camera',
  { tag: '@indexed' },
  async ({ page }) => {
    await openVisit(page);
    const choose = async () => {
      await target(page, '6KNXPKPKC8').dispatchEvent('click');
      await page
        .locator('.path-options [data-route=TOL]')
        .evaluate((el: HTMLButtonElement) => el.click());
    };
    await freezeMotion(page);
    await holdRequests(page, '**/atlas/layer-*', 'all', async (started) => {
      await choose();
      await started;
      await expect(page.locator('#board')).toHaveAttribute('aria-busy', 'true');
      await page.clock.runFor(300);
      await finished(page, '4MKPH5S');
      await button(page, 'Previous inspected position').evaluate((el: HTMLButtonElement) =>
        el.click(),
      );
      await expect(page.locator('#board')).toHaveAttribute('aria-busy', 'false');
    });
    await finished(page, '4MKPH5S');
    await choose();
    await expect(motion(page)).toHaveAttribute('data-order', 'TOL');
    await expect(motion(page)).toHaveAttribute('data-to', '6KNXPKPKC8');
    await page.clock.runFor(600);
    await finished(page, '6KNXPKPKC8');
    const origin = await point(center(page));
    await button(page, 'Previous inspected position').evaluate((el: HTMLButtonElement) =>
      el.click(),
    );
    await expect(motion(page)).toHaveAttribute('data-direction', 'back');
    await expect(motion(page)).toHaveAttribute('data-order', 'TOL');
    await expect(motion(page)).toHaveAttribute('data-to', '4MKPH5S');
    const card = motion(page).locator('.arrival');
    expect(distance(await point(card), origin)).toBeLessThan(1);
    const marks = motion(page).locator('.trace');
    await page.clock.runFor(288);
    await expect(marks.nth(2)).toHaveCSS('opacity', '1');
    await expect(marks.nth(0)).toHaveCSS('opacity', '0');
    await page.clock.runFor(80);
    await expect(marks.nth(1)).toHaveCSS('opacity', '1');
    await page.clock.runFor(80);
    await expect(marks.nth(0)).toHaveCSS('opacity', '1');
    const end = await point(card);
    await page.clock.runFor(80);
    await finished(page, '4MKPH5S');
    expect(distance(end, await point(target(page, '6KNXPKPKC8')))).toBeLessThan(1);
    // A search has no incoming piece. Back from it must not replay the last visit.
    await button(page, 'Previous inspected position').evaluate((el: HTMLButtonElement) =>
      el.click(),
    );
    await finished(page, start);
  },
);
