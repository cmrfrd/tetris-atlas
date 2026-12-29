import { expect } from '@playwright/test';
import { button, enabledPosition, positionInput, test } from '../fixtures';
import { stateFromId } from '../../../src/engine/state-id';
import { PARTITIONS, partition, projectPartition } from '../../../src/engine/network';
import { checkIndexedBoard } from '../board';
import {
  neighborhood,
  marker,
  nativeIndex,
  network,
  openExplorer,
  openNetwork,
  start,
} from './support';

test(
  'the browser stays in one network family across all five refill classes',
  { tag: '@indexed' },
  async ({ page }) => {
    await openExplorer(page);
    const hubs = network(page).locator('[data-group="126"][data-positions]');
    await expect(hubs).toHaveCount(5);
    const positions = await hubs.evaluateAll((dots) =>
      dots.reduce((sum, dot) => sum + Number(dot.getAttribute('data-positions')), 0),
    );
    expect(positions).toBe(1045331);

    const rank = positionInput(page);
    await expect(rank).toHaveValue('1');
    await expect(page.locator('.bag-name')).toHaveText('I J L O S T Z');
    for (const [residue, id, total] of [
      [0, '3Z', 210005],
      [8, '9CQZ', 209107],
      [6, '2KZ', 209217],
      [4, 'KZ', 208006],
      [2, 'BZ', 208996],
    ] as const) {
      await button(page, 'Network view').click();
      const dot = hubs.and(page.locator('[data-class="' + residue + '"]'));
      await expect(dot).toHaveAttribute('data-positions', String(total));
      await (residue === 0 ? marker(page) : dot.locator('.hit')).click();
      await expect(rank).toHaveValue('1');
      await expect(rank).toHaveAttribute('max', String(total));
      await expect(page.locator('.total')).toHaveText('of ' + total.toLocaleString('en-US'));
      await expect(button(page, 'Copy state ID')).toHaveText(id);
      for (const ordinal of [2, total]) {
        await rank.fill(String(ordinal));
        await rank.press('Enter');
        await expect(rank).toHaveValue(String(ordinal));
        await expect(page.locator('.board-residue')).toContainText('≡ ' + residue + ' (mod 10)');
        await expect(page.locator('.bag-name')).toHaveText('I J L O S T Z');
        await expect(page.locator('.choice')).toHaveCount(7);
        const board = await checkIndexedBoard(page);
        if (ordinal === 2 && residue === 0) expect(board).toBe('CQZ');
        expect(projectPartition(stateFromId(board)!)).toBe(partition(126, residue));
      }
      await expect(button(page, 'Next page')).toBeDisabled();
      await expect(button(page, 'Next board in group')).toBeDisabled();
    }
  },
);

test(
  'stepping changes one board while paging moves 200 within a bag and cell class',
  { tag: '@indexed' },
  async ({ page }) => {
    await openExplorer(page);
    await expect(network(page).locator('[data-positions]')).toHaveCount(PARTITIONS);

    const rank = positionInput(page);
    const dots = page.locator('.shelf canvas');
    const previous = button(page, 'Previous page');
    const next = button(page, 'Next page');
    const minus = button(page, 'Previous board in group');
    const plus = button(page, 'Next board in group');
    await expect(rank).toHaveValue('1');
    await expect(minus).toBeDisabled();
    await expect(previous).toBeDisabled();
    await expect(dots).toHaveAccessibleName('Positions 1 through 200');
    await rank.fill('200');
    await rank.press('Enter');
    await expect(rank).toHaveValue('200');
    await plus.click();
    await expect(rank).toHaveValue('201');
    await expect(dots).toHaveAccessibleName('Positions 201 through 400');
    await minus.click();
    await expect(rank).toHaveValue('200');
    await expect(previous).toBeDisabled();

    await button(page, 'Network view').click();
    await network(page).locator('[data-group="126"][data-class="8"] .hit').click();
    await expect(rank).toHaveValue('1');
    // Three neighboring boards in this family have different occupancies.
    await rank.fill('34215');
    await rank.press('Enter');
    const check = async (number: string, id: string) => {
      await expect(rank).toHaveValue(number);
      await expect(dots).toHaveAccessibleName('Positions 34201 through 34400');
      await expect(page.locator('.bag-name')).toHaveText('I J L O S T Z');
      await expect(page.locator('.board-residue')).toHaveText('18 ≡ 8 (mod 10)');
      await expect(button(page, 'Copy state ID')).toHaveText(id);
      await checkIndexedBoard(page);
    };
    await check('34215', 'GJ52VFZ');
    await minus.click();
    await check('34214', 'GJ513FZ');
    await plus.click();
    await check('34215', 'GJ52VFZ');
    await plus.click();
    await check('34216', 'GJ544KZ');
    await next.click();
    await expect(rank).toHaveValue('34416');
    await expect(dots).toHaveAccessibleName('Positions 34401 through 34600');
    await checkIndexedBoard(page);
    await previous.click();
    await check('34216', 'GJ544KZ');

    // The final page has 107 entries. Its unused space must never open another record.
    await rank.fill('209000');
    await rank.press('Enter');
    await expect(rank).toHaveValue('209000');
    await next.click();
    await expect(rank).toHaveValue('209107');
    await expect(dots).toHaveAccessibleName('Positions 209001 through 209107');
    await expect(next).toBeDisabled();
    await expect(plus).toBeDisabled();
    const last = await checkIndexedBoard(page);
    const { width, height } = (await dots.boundingBox())!;
    await dots.hover({ position: { x: width / 100, y: height / 8 } });
    await expect(dots).toHaveCSS('cursor', 'pointer');
    await dots.click({ position: { x: width - 3, y: height - 3 } });
    await expect(dots).not.toHaveCSS('cursor', 'pointer');
    await expect(page.locator('.hover-board')).toHaveCount(0);
    expect(await checkIndexedBoard(page)).toBe(last);
    await previous.click();
    await expect(rank).toHaveValue('208907');
    await next.click();
    await expect(rank).toHaveValue('209107');
    expect(await checkIndexedBoard(page)).toBe(last);
  },
);

test(
  'the four rows of 50 dots preview and open the same exact positions',
  { tag: '@indexed' },
  async ({ page }) => {
    await openExplorer(page);
    await expect(network(page).locator('[data-positions]')).toHaveCount(PARTITIONS);

    const rank = positionInput(page);
    await expect(rank).toHaveValue('1');
    const dots = page.locator('.shelf canvas');
    for (const [width, height] of [
      [1570, 900],
      [390, 844],
    ] as const) {
      await page.setViewportSize({ width, height });
      const rect = (await dots.boundingBox())!;
      for (const [row, col, ordinal] of [
        [0, 49, 50],
        [1, 0, 51],
        [2, 24, 125],
        [3, 49, 200],
      ] as const) {
        const position = { x: ((col + 0.5) * rect.width) / 50, y: ((row + 0.5) * rect.height) / 4 };
        await dots.hover({ position });
        const preview = page.locator('.hover-board');
        await expect(preview).toContainText(`Position ${ordinal}`);
        const facts = preview.locator('.state-facts');
        await expect(facts).toBeVisible();
        await expect(facts).toContainText('≡ 0 (mod 10)');
        const board = await facts.getAttribute('data-state-id');
        await dots.click({ position });
        await expect(rank).toHaveValue(String(ordinal));
        await expect(button(page, 'Copy state ID')).toHaveText(board!);
        await expect(page.locator('.hover-board')).toHaveCount(0);
        await checkIndexedBoard(page);
      }
    }
  },
);

test(
  'open the largest group and reach its last page with bounded reads',
  { tag: '@indexed' },
  async ({ page, request }) => {
    const { runs } = await nativeIndex(request);
    const groups = new Map<number, number>();
    for (const record of runs) {
      const group = record[0];
      groups.set(group, (groups.get(group) ?? 0) + record[3]);
    }
    const [group, count] = [...groups].sort((a, b) => b[1] - a[1])[0]!;
    expect(count).toBeGreaterThanOrEqual(2048);
    await openNetwork(page);

    await button(page, 'Inspect current board').waitFor();
    const reads: number[] = [];
    page.on('response', (r) => {
      if (/\/atlas\/(layer-|pages)/.test(r.url()))
        reads.push(Number(r.headers()['content-length']));
    });
    const firstPartition = group;
    const dot = network(page).locator(`[data-node="${firstPartition}"] .hit`);
    const rect = await dot.boundingBox();
    if (!rect) throw new Error('group has no coordinates');
    await page.mouse.move(rect.x + rect.width / 2, rect.y + rect.height / 2);
    await page.mouse.wheel(0, -2000);
    await expect(page.locator('.detail')).toHaveAttribute('data-group', String(group));
    const rank = positionInput(page);
    await expect(rank).toHaveValue('1');
    await rank.fill(String(count));
    await rank.press('Enter');
    await expect(button(page, 'Next board in group')).toBeDisabled();
    await expect(rank).toHaveValue(String(count));
    await expect(button(page, 'Next page')).toBeDisabled();
    await expect(button(page, 'Previous page')).toBeEnabled();
    await button(page, 'Previous board in group').click();
    await expect(rank).toHaveValue(String(count - 1));
    expect(reads.length).toBeGreaterThanOrEqual(3);
    expect(reads.length).toBeLessThan(10);
    expect(Math.max(...reads)).toBeLessThanOrEqual(1024 * 1024);
    await button(page, 'Return to the whole network').click();
    await expect(page.locator('.detail')).toHaveCount(0);
    await expect(marker(page)).toHaveAttribute('data-state', start);
  },
);

test(
  'autoplay keeps the position browser visible without fetching or selecting boards',
  { tag: '@indexed' },
  async ({ page }) => {
    const reads: string[] = [];
    page.on('request', (r) => {
      if (/\/atlas\/(pages|layer-)/.test(r.url())) reads.push(r.url());
    });
    await openExplorer(page);
    await expect(enabledPosition(page)).toHaveValue('1');
    await expect.poll(() => reads.length).toBeGreaterThan(1);
    const browser = page.getByRole('region', { name: 'Position browser' });
    const diagram = page.locator('.focus');
    const layout = async () =>
      Promise.all([
        browser.boundingBox(),
        diagram.boundingBox(),
        browser.locator('canvas').boundingBox(),
      ]);
    const initial = await layout();
    for (let n = 0; n < 3; n++) await button(page, 'Speed up').click();
    const prior = reads.length;
    await button(page, 'Play').click();
    await expect.poll(() => page.locator('.choice').count(), { intervals: [30] }).toBe(4);
    await expect(browser).toBeVisible();
    const browse = button(page, 'Pause to browse');
    await expect(browse).toBeEnabled();
    await expect(browser.locator('.strip')).toHaveAttribute('inert', '');
    await expect(browser.locator('.position-tools')).toHaveAttribute('inert', '');
    await expect(browser.locator('.find-state')).toBeVisible();
    await expect(browser.locator('#ordinal')).toHaveCount(0);
    await expect(button(page, 'Next board in group')).toHaveCount(0);
    await expect(button(page, 'Previous board in group')).toHaveCount(0);
    expect(await layout()).toEqual(initial);
    const dots = browser.locator('canvas');
    await expect(dots).toBeVisible();
    const box = (await dots.boundingBox())!;
    await page.mouse.click(box.x + box.width / 2, box.y + box.height / 2);
    await expect(browser.locator('.hover-board')).toHaveCount(0);
    await expect(button(page, 'Pause')).toBeVisible();
    await browse.hover();
    await expect(page.getByRole('tooltip')).toHaveText('Pause on the current board · Space');
    expect(reads).toHaveLength(prior);
    await browse.click();
    await expect(button(page, 'Play')).toBeEnabled();
    await expect.poll(() => reads.length).toBeGreaterThan(prior);
    await expect(browse).toHaveCount(0);
    await expect(page.getByRole('tooltip')).toHaveCount(0);
    await expect(browser.locator('#ordinal:enabled')).toHaveValue(/^\d+$/);
    await expect(button(page, 'Find by State ID')).toBeEnabled();
    await expect(browser.locator('.strip')).not.toHaveAttribute('inert', '');
    expect(await layout()).toEqual(initial);
    await expect(neighborhood(page)).toHaveAttribute(
      'data-state',
      (await marker(page).getAttribute('data-state'))!,
    );
  },
);

test(
  'the muted position browser explains itself on first load and restores the paused page',
  { tag: '@indexed' },
  async ({ page }) => {
    await page.setViewportSize({ width: 390, height: 844 });
    await page.emulateMedia({ reducedMotion: 'no-preference' });
    await page.goto('/');
    const browser = page.getByRole('region', { name: 'Position browser' });
    await expect(browser.getByText('Pause to browse')).toBeVisible();
    await expect(button(page, 'Pause')).toBeVisible();
    await button(page, 'How to browse positions').click();
    await expect(page.getByRole('dialog')).toContainText('Pause to browse');
    await page.keyboard.press('Escape');
    await expect(page.getByRole('dialog')).toHaveCount(0);
    const frame = await browser.boundingBox();
    const browse = button(page, 'Pause to browse');
    await browse.press('Enter');
    await expect(button(page, 'Play')).toBeEnabled();
    const rank = browser.getByRole('spinbutton', { name: 'Position in group' });
    await expect(rank).toHaveValue(/^\d+$/);
    expect(await browser.boundingBox()).toEqual(frame);
    const current = Number(await rank.inputValue()) - 1;
    const canvas = browser.locator('canvas');
    const first = Number(await canvas.getAttribute('data-first'));
    const count = Number(await canvas.getAttribute('data-count'));
    expect(first).toBeLessThanOrEqual(current);
    expect(current).toBeLessThan(first + count);
    await canvas.hover();
    await expect(page.locator('.hover-board')).toBeVisible();
    await button(page, 'Play').click();
    await expect(browse).toBeEnabled();
    await expect(page.locator('.hover-board')).toHaveCount(0);
    await browse.press('Space');
    await expect(rank).toHaveValue(/^\d+$/);
    await expect(button(page, 'Play')).toBeEnabled();
    await button(page, 'Restart').click();
    await expect(rank).toHaveValue('1');
    await expect(canvas).toHaveAttribute('data-first', '0');
  },
);

test(
  'the position strip stays centered on the diagram and clear of the camera',
  { tag: '@indexed' },
  async ({ page }) => {
    await openExplorer(page);

    const strip = page.locator('.shelf canvas');
    await expect(strip).toBeVisible();
    for (const [width, height] of [
      [1512, 982],
      [1330, 820],
      [1119, 659],
      [535, 350],
      [568, 320],
      [390, 844],
      [320, 568],
    ] as const) {
      await page.setViewportSize({ width, height });
      await expect
        .poll(() =>
          strip.evaluate((canvas) => {
            const rect = (selector: string) =>
              document.querySelector(selector)!.getBoundingClientRect();
            const center = (box: DOMRect) => box.left + box.width / 2;
            const browser = rect('.collection');
            const camera = rect('.camera');
            const title = rect('.collection-heading .control-label');
            const previous = rect('.strip button:first-child');
            const next = rect('.strip button:last-child');
            const search = rect('.find-state');
            return (
              Math.abs(center(canvas.getBoundingClientRect()) - center(rect('.focus'))) < 0.5 &&
              Math.abs(center(rect('.address')) - center(rect('.focus'))) < 0.5 &&
              (browser.right <= camera.left || browser.bottom <= camera.top) &&
              Math.abs(center(title) - center(previous)) < 0.5 &&
              Math.abs(center(search) - center(next)) < 0.5 &&
              title.right <= rect('.address').left &&
              rect('.address').right <= search.left &&
              previous.right <= canvas.getBoundingClientRect().left &&
              canvas.getBoundingClientRect().right <= next.left &&
              previous.left >= browser.left - 1 &&
              next.right <= browser.right + 1 &&
              [previous, next, search].every((box) => box.width >= 24 && box.height >= 24)
            );
          }),
        )
        .toBe(true);
    }
    await expect(button(page, 'Zoom into positions')).toHaveCount(0);
    await expect(button(page, 'Zoom out of positions')).toHaveCount(0);
    await button(page, 'Next board in group').hover();
    await expect(page.getByRole('tooltip')).toHaveText('Next position · +1');
    await button(page, 'Next page').hover();
    await expect(page.getByRole('tooltip')).toHaveText('Next page · 201–400');
  },
);

test(
  'position previews start without a timer and discard an older read',
  { tag: '@indexed' },
  async ({ page }) => {
    await openExplorer(page);
    await expect(network(page).locator('[data-positions]')).toHaveCount(PARTITIONS);

    await expect(page.locator('#ordinal')).toHaveValue('1');
    const strip = page.locator('.shelf canvas');
    const facts = page.locator('.hover-board .state-facts');
    const { width, height } = (await strip.boundingBox())!;
    // The first page straddles two archive layers. Position 1 is already
    // loaded, while the next records in this class first appear at depth 35.
    const first = { x: width / 100, y: height / 8 };
    await strip.hover({ position: first });
    await expect(facts).toHaveAttribute('data-state-id', '3Z');

    let release!: () => void;
    const blocked = new Promise<void>((resolve) => {
      release = resolve;
    });
    await page.route(
      '**/atlas/layer-*',
      async (route) => {
        await blocked;
        await route.continue();
      },
      { times: 1 },
    );
    try {
      const lookup = page.waitForRequest('**/atlas/layer-*');
      await strip.hover({ position: { x: width * 0.76, y: height / 2 } });
      await lookup;
      await expect(facts).toHaveCount(0);
      // Prevent a delayed preview from passing just because the browser waited for it.
      await page.clock.install();
      await page.clock.pauseAt(new Date(Date.now() + 1000));
      await strip.evaluate((canvas, point) => {
        const r = canvas.getBoundingClientRect();
        canvas.dispatchEvent(
          new PointerEvent('pointermove', {
            bubbles: true,
            pointerType: 'mouse',
            clientX: r.left + point.x,
            clientY: r.top + point.y,
          }),
        );
      }, first);
      await expect(facts).toHaveAttribute('data-state-id', '3Z');
    } finally {
      release();
      await page.clock.resume();
    }
    await page.unrouteAll({ behavior: 'wait' });
    await expect(facts).toHaveAttribute('data-state-id', '3Z');
    await expect(page.locator('#ordinal')).toHaveValue('1');
    await page.mouse.move(0, 0);
    await expect(page.locator('.hover-board')).toHaveCount(0);
  },
);
