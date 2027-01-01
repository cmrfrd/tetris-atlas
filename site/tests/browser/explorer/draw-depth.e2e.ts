import { expect } from '@playwright/test';
import { button, test } from '../fixtures';
import { stateFromId } from '../../../src/engine/state-id';
import { available } from '../../../src/engine/pieces';
import { project } from '../../../src/engine/network';
import { checkIndexedBoard, THREE_DRAWS } from '../board';
import {
  neighborhood,
  firstBag,
  hoverTarget,
  marker,
  network,
  openExplorer,
  openNetwork,
  start,
  tabKey,
} from './support';

test('the inset never blocks a landing on an outer ring', async ({ page }) => {
  await openExplorer(page);
  for (const depth of [2, 3]) {
    await button(page, `Show ${depth} draws`).click();
    if (depth === 2) await button(page, 'Merge paths').click();
    await expect(page.locator('.choice')).toHaveCount(depth === 2 ? 49 : THREE_DRAWS.fullBagPaths);
    for (const [width, height] of [
      [1280, 810],
      [1024, 740],
      [390, 844],
    ] as const) {
      await page.setViewportSize({ width, height });
      await expect
        .poll(() =>
          page.locator('.choice').evaluateAll((choices) =>
            choices
              .filter((choice) => {
                const box = choice.querySelector('.cutout')!.getBoundingClientRect();
                return !choice.contains(
                  document.elementFromPoint(box.x + box.width / 2, box.y + box.height / 2),
                );
              })
              .map((el) => el.getAttribute('data-path')),
          ),
        )
        .toEqual([]);
    }
  }
});

test('draw depth help explains the rings and leaves the selected depth alone', async ({ page }) => {
  await openExplorer(page);
  await button(page, 'Show 2 draws').click();
  await button(page, 'What is draw depth?').hover();
  const info = page.locator('.info');
  await expect(info).toContainText('how many pieces ahead you can preview');
  await expect(info).toContainText('every possible next piece');
  await expect(info).toContainText('Choose 2 or 3 to add a ring');
  await expect(info).toContainText('change depth while playing');
  await expect(info).toContainText('without seeing future draws');
  await page.keyboard.press('Escape');
  await expect(info).toHaveCount(0);
  await expect(page.locator('.choice')).toHaveCount(49);
  await expect(neighborhood(page)).toHaveAttribute('data-state', start);
});

test('deep previews follow the pointer, flip at the edge and anchor keyboard focus to the board', async ({
  page,
}) => {
  await openExplorer(page);
  const card = page.locator('.path-preview');
  const branch = (code: string) => page.locator(`[data-path="${code}"]`);
  const hit = (code: string) => branch(code).locator('rect[fill="transparent"]');
  await hit('I').hover();
  await expect(card).toHaveCount(0);
  await button(page, 'Show 2 draws').click();
  await button(page, 'Merge paths').click();
  await hit('IO').hover();
  await expect(card).toContainText('I → O');
  await expect(card).toHaveCSS('pointer-events', 'none');
  async function gap(code: string) {
    const source = (await branch(code).locator('.cutout').boundingBox())!;
    const preview = (await card.boundingBox())!;
    return Math.round(
      Math.max(preview.x - source.x - source.width, source.x - preview.x - preview.width),
    );
  }
  expect(await gap('IO')).toBeGreaterThan(0);
  expect(await gap('IO')).toBeLessThan(26);
  const box = (await hit('IO').boundingBox())!;
  const before = (await card.boundingBox())!;
  await page.mouse.move(box.x + box.width / 2, box.y + box.height / 2 + 6);
  await expect
    .poll(async () => Math.round((await card.boundingBox())!.y - before.y))
    .toBeGreaterThanOrEqual(5);
  await hit('LO').hover();
  await expect(card).toContainText('L → O');
  const edge = (await hit('LO').boundingBox())!;
  const left = (await card.boundingBox())!;
  expect(left.x + left.width).toBeLessThan(edge.x + edge.width / 2);
  expect(left.x).toBeGreaterThan(0);
  await page.mouse.move(0, 0);
  await expect(card).toHaveCount(0);
  await button(page, 'Show 3 draws').click();
  await branch('IOS').focus();
  await expect(card).toContainText('I → O → S');
  expect(await gap('IOS')).toBeGreaterThan(0);
  await button(page, 'Zoom in').click();
  await hit('I').hover();
  await expect(card).toBeInViewport({ ratio: 0.99 });
  expect(await gap('I')).toBeGreaterThan(0);
  await button(page, 'Show 1 draw').click();
  await expect(card).toHaveCount(0);
  await expect(neighborhood(page)).toHaveAttribute('data-state', start);
});

test('one Tab stop reaches the whole diagram, and arrows only preview paths inside it', async ({
  page,
  browserName,
}) => {
  await openExplorer(page);
  const depth = button(page, 'Show 3 draws');
  const branch = (path: string) => neighborhood(page).locator(`.choice[data-path="${path}"]`);
  const stops = neighborhood(page).locator('.choice[tabindex="0"]');
  await depth.click();
  await button(page, 'Merge paths').click();
  await expect(neighborhood(page).locator('.choice')).toHaveCount(THREE_DRAWS.fullBagPaths);
  await expect(stops).toHaveCount(1);
  await depth.focus();
  for (const [key, path] of [
    ['Tab', 'I'],
    ['ArrowUp', 'I'],
    ['ArrowLeft', 'Z'],
    ['ArrowRight', 'I'],
    ['ArrowRight', 'J'],
    ['ArrowDown', 'JI'],
    ['ArrowLeft', 'JZ'],
    ['ArrowRight', 'JI'],
    ['ArrowDown', 'JIL'],
    ['ArrowDown', 'JIL'],
    ['ArrowUp', 'JI'],
  ] as const) {
    await page.keyboard.press(key);
    await expect(branch(path)).toBeFocused();
    await expect(stops).toHaveAttribute('data-path', path);
  }
  await expect(page.locator('.path-preview')).toContainText('J → I');
  await expect(neighborhood(page)).toHaveAttribute('data-state', start);
  await expect(button(page, 'Back one piece')).toBeDisabled();
  const tab = await tabKey(page, browserName);
  await page.keyboard.press(tab);
  await expect(button(page, 'Return to graph')).toBeFocused();
  await page.keyboard.press('Shift+' + tab);
  await expect(branch('JI')).toBeFocused();
  await page.keyboard.press('Shift+' + tab);
  await expect(depth).toBeFocused();

  await button(page, 'Show 1 draw').click();
  await expect(stops).toHaveAttribute('data-path', 'J');
  await depth.focus();
  await page.keyboard.press('Tab');
  await expect(branch('J')).toBeFocused();
  const target = await branch('J').getAttribute('data-target');
  await page.keyboard.press('Enter');
  await expect(neighborhood(page)).toHaveAttribute('data-state', target!);
  await expect(stops).toHaveCount(1);
  await button(page, 'Return to graph').focus();
  await page.keyboard.press('ArrowLeft');
  await expect(neighborhood(page)).toHaveAttribute('data-state', start);
  await page.keyboard.press('ArrowRight');
  await expect(neighborhood(page)).not.toHaveAttribute('data-state', start);
});

test('Space follows the focused path even when another path has the same target', async ({
  page,
}) => {
  await openExplorer(page);
  await button(page, 'Show 3 draws').click();
  await button(page, 'Merge paths').click();
  const path = neighborhood(page).locator('.choice[data-path="ISO"]');
  await path.focus();
  const prior = await neighborhood(page)
    .locator('.choice[data-path="IS"]')
    .getAttribute('data-target');
  await page.keyboard.press('Space');
  await expect(neighborhood(page)).toHaveAttribute('data-state', 'KPKFR');
  await expect(button(page, 'Play')).toBeEnabled();
  await button(page, 'Back one piece').click();
  await expect(neighborhood(page)).toHaveAttribute('data-state', prior!);
});

test('draw depth traces convergent paths without playing them and undo visits each intermediate board', async ({
  page,
}) => {
  await openExplorer(page);
  const choices = page.locator('.choice');
  const route = (path: string) => page.locator(`.choice[data-path="${path}"]`);
  await expect(button(page, 'Show 1 draw')).toHaveAttribute('aria-pressed', 'true');
  await button(page, 'Show 2 draws').click();
  await expect(choices).toHaveCount(7 + 42);
  const middle = await route('IO').getAttribute('data-target');
  await button(page, 'Show 3 draws').click();
  await button(page, 'Merge paths').click();
  await expect(choices).toHaveCount(THREE_DRAWS.fullBagPaths);
  await expect(route('IOS')).toHaveAttribute('data-target', 'KPKFR');
  await expect(route('ISO')).toHaveAttribute('data-target', 'KPKFR');
  const landing = route('IOS').locator('rect[fill="transparent"]');
  await landing.hover();
  await expect(page.locator('.path-preview')).toContainText('I → O → S');
  await expect(page.locator('.path-preview')).toContainText('Also via I → S → O');
  await expect(route('ISO')).not.toHaveAttribute('data-muted', 'true');
  await expect(route('J')).toHaveAttribute('data-muted', 'true');
  await expect(neighborhood(page)).toHaveAttribute('data-state', start);
  await expect(button(page, 'Play I')).toHaveAttribute('aria-pressed', 'true');
  await landing.click();
  await expect(neighborhood(page)).toHaveAttribute('data-state', 'KPKFR');
  await expect(page.locator('.path-preview')).toHaveCount(0);
  await expect(choices).toHaveCount(4 + 12 + 24);
  await button(page, 'Show 1 draw').click();
  for (const id of [middle!, '297X', start]) {
    await button(page, 'Back one piece').click();
    await expect(neighborhood(page)).toHaveAttribute('data-state', id);
  }
  await expect(button(page, 'Back one piece')).toBeDisabled();
});

test('depth changes supersede pending branches and never pause or reset playback', async ({
  page,
}) => {
  await openExplorer(page);
  const selector = (n: number) => button(page, `Show ${n} draw${n === 1 ? '' : 's'}`);
  await selector(3).click();
  await selector(2).click();
  await expect(page.locator('.choice')).toHaveCount(49);
  await button(page, 'Play').click();
  await expect(selector(2)).toHaveAttribute('aria-pressed', 'true');
  await expect(neighborhood(page)).not.toHaveAttribute('data-state', start);
  for (const depth of [3, 1, 2]) {
    const before = await neighborhood(page).getAttribute('data-state');
    await selector(depth).click();
    await expect(button(page, 'Pause')).toBeVisible();
    await expect(selector(depth)).toHaveAttribute('aria-pressed', 'true');
    await expect(neighborhood(page)).toHaveAttribute('data-depth', String(depth));
    await expect(neighborhood(page)).not.toHaveAttribute('data-state', before!);
    await expect
      .poll(() =>
        neighborhood(page).evaluate((el) =>
          Math.max(
            ...Array.from(
              el.querySelectorAll('.choice'),
              (c) => c.getAttribute('data-path')!.length,
            ),
          ),
        ),
      )
      .toBe(depth);
  }
  await button(page, 'Pause').click();
  await expect(selector(2)).toHaveAttribute('aria-pressed', 'true');
  await expect(page.locator('.focus')).toHaveAttribute('aria-busy', 'false');
});

test('a paused bag preview has the same emphasis as hovering its successor at every depth', async ({
  page,
}) => {
  await openExplorer(page);
  const choice = neighborhood(page).locator('.choice[data-path=T]');
  const other = neighborhood(page).locator('.choice[data-path=I]');
  const emphasis = async () => ({
    color: await choice.evaluate((el) => getComputedStyle(el).color),
    fill: await choice.locator('.cutout').evaluate((el) => getComputedStyle(el).fill),
    arrow: await choice.locator('.arrow').getAttribute('d'),
    other: await other.locator('.board-ink').evaluate((el) => getComputedStyle(el).opacity),
  });
  for (const depth of [1, 2, 3]) {
    await button(page, depth === 1 ? 'Show 1 draw' : `Show ${depth} draws`).click();
    await expect(neighborhood(page).locator('.choice')).toHaveCount(
      [7, 49, THREE_DRAWS.emptyBoardStates][depth - 1]!,
    );
    await hoverTarget(button(page, 'Play I'));
    await expect(other).toHaveAttribute('data-preview', 'true');
    const inactive = await emphasis();
    await hoverTarget(button(page, 'Play T'));
    await expect(choice).toHaveAttribute('data-preview', 'true');
    const fromBag = await emphasis();
    expect(fromBag.color).not.toBe(inactive.color);
    expect(fromBag.fill).not.toBe(inactive.fill);
    await expect(neighborhood(page).locator('[aria-current=step]')).toHaveCount(0);
    await choice.locator('rect[fill=transparent]').hover();
    expect(await emphasis()).toEqual(fromBag);
  }
});

test('dimmed piece badges completely hide the arrow behind each letter', async ({ page }) => {
  await openExplorer(page);
  for (const piece of 'JLO') await button(page, 'Play ' + piece).click();
  await button(page, 'Show 2 draws').click();
  await expect(page.locator('.draw-link').first()).toBeAttached();
  for (const merged of [true, false]) {
    if (!merged) await button(page, 'Merge paths').click();
    await page.locator('.choice[data-path=T]').focus();
    for (const selector of [
      '.choice[data-path=I][data-muted] .badge circle',
      ...(merged ? ['.draw-links .badge[data-lit=false] circle'] : []),
    ]) {
      const badge = page.locator(selector).first();
      await expect(badge).toBeVisible();
      const box = (await badge.boundingBox())!;
      // Stay inside the solid disc, away from the antialiased rim. Comparing
      // two renders of the same letter avoids font and platform baselines.
      const side = Math.floor(box.width / 2);
      expect(side).toBeGreaterThan(3);
      const clip = {
        x: Math.round(box.x + (box.width - side) / 2),
        y: Math.round(box.y + (box.height - side) / 2),
        width: side,
        height: side,
      };
      for (const colorScheme of ['dark', 'light'] as const) {
        await page.emulateMedia({ colorScheme });
        const normal = await page.screenshot({ clip });
        const withoutArrows = await page.screenshot({
          clip,
          style: '.choice .arrow, .draw-link { visibility: hidden }',
        });
        expect(normal).toEqual(withoutArrows);
      }
    }
  }
});

test('Interactive emphasizes only the live draw at every depth', async ({ page }) => {
  await openExplorer(page);
  // Inspect the same draw at all three depths, even on a busy runner. The next
  // test exercises real-time animation through a complete bag.
  await page.clock.install();
  await page.clock.pauseAt(new Date(Date.now() + 1000));
  const current = neighborhood(page).locator('.choice[aria-current=step]');
  const letter = page.locator('.bag-name [aria-current=true]');
  const other = neighborhood(page).locator('.choice[data-path=I]');
  for (const depth of [1, 2, 3]) {
    await button(page, depth === 1 ? 'Show 1 draw' : `Show ${depth} draws`).click();
    await expect(neighborhood(page).locator('.choice')).toHaveCount(
      [7, 49, THREE_DRAWS.emptyBoardStates][depth - 1]!,
    );
    await hoverTarget(button(page, 'Play T'));
    await expect(current).toHaveCount(0);
    await expect(letter).toHaveCount(0);
    await button(page, 'Play').click();
    await expect(current).toHaveAttribute('data-path', 'T');
    await expect(letter).toHaveText('T');
    await expect(current.locator('.board-ink')).toHaveCSS('opacity', '1');
    await expect(other.locator('.board-ink')).toHaveCSS('opacity', '0.54');
    await expect(other.locator('.arrow')).toHaveCSS('opacity', '0.54');
    await expect(other.locator('.badge')).toHaveCSS('opacity', '1');
    await expect(other).toHaveCSS('opacity', '1');
    await expect(other.locator('.cutout')).toHaveCSS('opacity', '1');
    const background = await other.locator('.cutout').evaluate((el) => getComputedStyle(el).fill);
    await expect(current.locator('.cutout')).not.toHaveCSS('fill', background);
    await expect(
      page.locator('.outgoing [aria-current=step], .game [aria-current=step]'),
    ).toHaveCount(0);
    await button(page, 'Pause').click();
    await expect(current).toHaveCount(0);
    await expect(letter).toHaveCount(0);
    await expect(other.locator('.board-ink')).toHaveCSS('opacity', '1');
  }
});

for (const merged of [false, true]) {
  const mode = merged ? 'merged' : 'separate';
  test(`fast animated playback keeps all ${mode} paths in sync through a refill`, async ({
    page,
  }) => {
    await openExplorer(page);
    await button(page, 'Show 3 draws').click();
    if (!merged) await button(page, 'Merge paths').click();
    await expect(page.locator('.choice')).toHaveCount(
      merged ? THREE_DRAWS.emptyBoardStates : THREE_DRAWS.fullBagPaths,
    );
    await page.emulateMedia({ reducedMotion: 'no-preference' });
    for (let n = 0; n < 3; n++) await button(page, 'Speed up').click();
    const roots = await page.evaluate(async (merged) => {
      const graph = document.querySelector<SVGSVGElement>('.neighborhood')!;
      const board = document.querySelector<HTMLCanvasElement>('#board')!;
      const roots: { id: string; counts: number[] }[] = [];
      const start = performance.now();
      document.querySelector<HTMLButtonElement>('[aria-label=Play]')!.click();
      while (roots.length < 9) {
        await new Promise(requestAnimationFrame);
        if (performance.now() - start > 15000) throw Error('playback stalled');
        const id = graph.dataset.state;
        if (!id || id !== board.dataset.state || graph.dataset.depth !== '3')
          throw Error('board and graph diverged');
        if (merged !== graph.hasAttribute('data-merged') || document.querySelector('.draw-motion'))
          throw Error('fast playback changed modes or started a transition');
        const piece = document.querySelector('.draw[aria-pressed=true]')?.textContent;
        const current = graph.querySelectorAll<SVGGElement>('.choice[aria-current=step]');
        const letter = document.querySelector('.bag-name [aria-current]')?.textContent?.trim();
        // A frame can arrive before React commits the Play click. The paused
        // board must have no highlight, and every frame after that must have one.
        if (document.querySelector('.player[data-playing=false]')) {
          if (roots.length || piece || letter || current.length)
            throw Error('unexpected paused frame');
          continue;
        }
        if (
          !piece ||
          letter !== piece ||
          current.length !== 1 ||
          current[0]!.dataset.path !== piece
        )
          throw Error('the highlighted branch and the falling piece diverged');
        if (roots.at(-1)?.id === id) continue;
        const counts = [0, 0, 0];
        for (const choice of graph.querySelectorAll('.choice')) {
          const level = choice.getAttribute('data-path')!.length - 1;
          // A single shared board represents all of its distinct draw orders.
          counts[level] = counts[level]! + Number(choice.getAttribute('data-paths') ?? 1);
        }
        roots.push({ id, counts });
      }
      document.querySelector<HTMLButtonElement>('[aria-label=Pause]')!.click();
      return roots;
    }, merged);
    for (const { id, counts } of roots) {
      let n = available(stateFromId(id)!.remaining).length;
      let width = 1;
      expect(counts).toEqual(
        [1, 2, 3].map(() => {
          width *= n;
          n = n === 1 ? 7 : n - 1;
          return width;
        }),
      );
    }
    expect(roots.some((r) => r.counts[0] === 1)).toBe(true);
    await expect(button(page, 'Show 3 draws')).toHaveAttribute('aria-pressed', 'true');
  });
}

test(
  'an indexed depth-three path crosses the refill and returns to its exact parent',
  { tag: '@indexed' },
  async ({ page }) => {
    await openNetwork(page);
    const id = project({ remaining: firstBag[5]!.remaining });
    await network(page).locator(`[data-group="${id}"][data-class="4"] .hit`).click();
    await expect(page.locator('.choice')).toHaveCount(1);
    const root = await checkIndexedBoard(page);
    await button(page, 'Show 3 draws').click();
    await button(page, 'Merge paths').click();
    await expect(page.locator('.choice')).toHaveCount(1 + 7 + 42);
    const code = firstBag[6]!.piece + 'IJ';
    const path = page.locator(`[data-path="${code}"]`);
    const target = await path.getAttribute('data-target');
    await path.focus();
    await page.keyboard.press('Enter');
    await expect(neighborhood(page)).toHaveAttribute('data-state', target!);
    expect(await checkIndexedBoard(page)).toBe(target);
    await expect(page.locator('.bag-name')).toHaveText('L O S T Z');
    await expect(marker(page)).toHaveAttribute('data-state', target!);
    await button(page, 'Previous inspected position').click();
    await expect(neighborhood(page)).toHaveAttribute('data-state', root);
    await expect(page.locator('.choice')).toHaveCount(50);
    // Only one draw is legal here. Starting this game must show the exact
    // refill we previewed, with three complete rings from the new full bag.
    const forced = page.locator(`[data-path="${firstBag[6]!.piece}"]`);
    const refill = await forced.getAttribute('data-target');
    await button(page, 'Slow down').click();
    await button(page, 'Play').click();
    await expect(page.locator('.detail')).toHaveAttribute('data-live', 'true');
    await expect(neighborhood(page)).toHaveAttribute('data-state', refill!);
    await button(page, 'Pause').click();
    await expect(button(page, 'Show 3 draws')).toHaveAttribute('aria-pressed', 'true');
    await expect(page.locator('.choice')).toHaveCount(THREE_DRAWS.fullBagPaths);
    expect(await checkIndexedBoard(page)).toBe(refill);
  },
);
