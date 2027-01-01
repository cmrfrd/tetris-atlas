import { expect } from '@playwright/test';
import { button, holdRequests, positionInput, test } from '../fixtures';
import { stateFromId } from '../../../src/engine/state-id';
import { BAG_ORDER } from '../../../src/engine/pieces';
import { PARTITIONS, project } from '../../../src/engine/network';
import { checkIndexedBoard } from '../board';
import {
  neighborhood,
  firstBag,
  hoverTarget,
  marker,
  nativeIndex,
  network,
  nextSamples,
  openExplorer,
  openIndexedExplorer,
  openNetwork,
  start,
} from './support';

test(
  'the current-board inspector plays a draw and follows undo',
  { tag: '@indexed' },
  async ({ page }) => {
    const reads: string[] = [];
    page.on('request', (r) => {
      if (/\/atlas\/(layer-|pages)/.test(r.url())) reads.push(r.headers()['range'] ?? '');
    });
    await openExplorer(page);

    await expect(neighborhood(page)).toHaveAttribute('data-state', start);
    await expect(page.locator('.choice')).toHaveCount(7);
    await expect.poll(() => reads.length).toBeGreaterThan(1);
    await page.locator('.choice[data-piece=I]').click();
    await expect(neighborhood(page)).toHaveAttribute('data-state', '297X');
    await expect(page.locator('.choice')).toHaveCount(6);
    await button(page, 'Back one piece').click();
    await expect(neighborhood(page)).toHaveAttribute('data-state', start);
    await page.keyboard.press('Escape');
    await expect(marker(page)).toBeVisible();
    expect(reads.every((r) => /^bytes=\d+-\d+$/.test(r))).toBe(true);
  },
);

test(
  'switching views preserves the indexed board, ordinal and history until Escape',
  { tag: '@indexed' },
  async ({ page }) => {
    await openExplorer(page);
    const saved = await marker(page).getAttribute('data-state');

    const rank = positionInput(page);
    await expect(rank).toHaveValue('1');
    const head = await checkIndexedBoard(page);
    await button(page, 'Next board in group').click();
    await expect(rank).toHaveValue('2');
    await expect(neighborhood(page)).not.toHaveAttribute('data-state', head!);
    await checkIndexedBoard(page);
    await rank.fill('103');
    await rank.press('Enter');
    await expect(rank).toHaveValue('103');
    const branch = await checkIndexedBoard(page);
    await page.locator('.choice[data-piece=O]').click();
    await expect(page.locator('.choice')).toHaveCount(6);
    await checkIndexedBoard(page);
    await expect(button(page, 'Play O')).toBeDisabled();
    await button(page, 'Previous inspected position').click();
    await expect(neighborhood(page)).toHaveAttribute('data-state', branch!);
    await checkIndexedBoard(page);
    await button(page, 'Network view').click();
    await expect(marker(page)).toHaveAttribute('data-state', branch);
    await expect(page.locator('#board')).toHaveAttribute('data-state', branch);
    await expect(button(page, 'Play')).toBeEnabled();
    await button(page, 'Interactive').click();
    await expect(neighborhood(page)).toHaveAttribute('data-state', branch);
    await expect(rank).toHaveValue('103');
    await button(page, 'Previous inspected position').click();
    await expect(rank).toHaveValue('2');
    await page.keyboard.press('Escape');
    await expect(marker(page)).toHaveAttribute('data-state', saved!);
    await expect(page.locator('#board')).toHaveAttribute('data-state', saved!);
    await expect(button(page, 'Previous inspected position')).toHaveCount(0);
  },
);

test(
  'a position strip selection updates the well and can become a playable starting board',
  { tag: '@indexed' },
  async ({ page }) => {
    await openIndexedExplorer(page);

    const rank = positionInput(page);
    await expect(rank).toHaveValue('1');
    const strip = page.locator('.shelf canvas');
    const rect = (await strip.boundingBox())!;
    await strip.click({ position: { x: rect.width * 0.72, y: rect.height / 2 } });
    await expect(rank).toHaveValue(/^[2-9]$|^\d{2,}$/);
    const root = await checkIndexedBoard(page);
    await hoverTarget(button(page, 'Play L'));
    await expect(page.locator('#board')).toHaveAttribute('aria-label', /L at column/);
    expect(await checkIndexedBoard(page)).toBe(root);
    await nextSamples(page, BAG_ORDER.indexOf('T'));
    await button(page, 'Step forward').click();
    await expect(page.locator('.choice')).toHaveCount(6);
    const child = await checkIndexedBoard(page);
    await expect(button(page, 'Play T')).toBeDisabled();
    await expect(page.locator('.draw[data-last=true]')).toHaveText('T');
    await expect(page.locator('.draw[aria-pressed=true]')).toHaveCount(0);
    await button(page, 'Previous inspected position').click();
    await expect(neighborhood(page)).toHaveAttribute('data-state', root);
    await expect(button(page, 'Play T')).toHaveAttribute('aria-pressed', 'true');
    await page.keyboard.press('t');
    await expect(neighborhood(page)).toHaveAttribute('data-state', child);
    await checkIndexedBoard(page);
    // Inspect the new undo root before autoplay can add a piece. Worker
    // replies are real and the clock resumes before the next manual step.
    await page.clock.install();
    await page.clock.pauseAt(new Date(Date.now() + 1000));
    await button(page, 'Play').click();
    await expect(page.locator('.detail')).toHaveAttribute('data-live', 'true');
    await expect(marker(page)).toHaveAttribute('data-state', child);
    await button(page, 'Pause').click();
    await expect(button(page, 'Back one piece')).toBeDisabled();
    await page.clock.resume();
    await button(page, 'Step forward').click();
    await expect(page.locator('.choice')).toHaveCount(5);
    await checkIndexedBoard(page);
    await button(page, 'Back one piece').click();
    await expect(neighborhood(page)).toHaveAttribute('data-state', child);
    await button(page, 'Restart').click();
    await expect(neighborhood(page)).toHaveAttribute('data-state', start);
    expect(await checkIndexedBoard(page)).toBe(start);
    await expect(marker(page)).toHaveAttribute('data-state', start);
    await expect(button(page, 'Back one piece')).toBeDisabled();
  },
);

test(
  'a solid dot with one piece left reaches the same refill in the index and the player',
  { tag: '@indexed' },
  async ({ page }) => {
    await openNetwork(page);
    await expect(network(page).locator('[data-positions]')).toHaveCount(PARTITIONS);
    const { remaining } = firstBag[5]!;
    const id = project({ remaining });
    const group = network(page).locator(`[data-group="${id}"][data-class="4"]`);
    await expect(group.locator('.dot')).toHaveCount(1);
    await hoverTarget(group.locator('.hit'));
    await expect(page.locator('.tip')).toContainText('Bag 1 · Draw 7 of 35');
    await expect(page.locator('.tip')).toContainText('distinct boards');
    await group.locator('.hit').click();
    await expect(page.locator('.detail')).toHaveAttribute('data-live', 'false');
    await expect(page.locator('.choice')).toHaveCount(1);
    const selected = await checkIndexedBoard(page);
    expect(stateFromId(selected)!.remaining).toBe(remaining);
    await button(page, 'Step forward').click();
    await expect(page.locator('.choice')).toHaveCount(7);
    const refill = await checkIndexedBoard(page);
    await page.keyboard.press('ArrowLeft');
    await expect(neighborhood(page)).toHaveAttribute('data-state', selected);
    await button(page, 'Play').click();
    await expect(page.locator('.detail')).toHaveAttribute('data-live', 'true');
    await button(page, 'Pause').click();
    await expect(marker(page)).toHaveAttribute('data-state', selected);
    await button(page, 'Step forward').click();
    await expect(neighborhood(page)).toHaveAttribute('data-state', refill);
    await checkIndexedBoard(page);
    await button(page, 'Back one piece').click();
    await expect(neighborhood(page)).toHaveAttribute('data-state', selected);
    await expect(button(page, 'Back one piece')).toBeDisabled();
  },
);

test(
  'a slow lookup cannot flash the original game or commit an outdated selection',
  { tag: '@indexed' },
  async ({ page }) => {
    await openIndexedExplorer(page);
    const board = page.locator('#board');
    const saved = (await board.getAttribute('data-state'))!;

    const rank = positionInput(page);
    await expect(rank).toHaveValue('1');
    const firstBoard = await checkIndexedBoard(page);
    const picture = () => board.evaluate((el: HTMLCanvasElement) => el.toDataURL());
    const before = await picture();
    await holdRequests(page, '**/atlas/layer-*', 'next', async (started) => {
      await rank.fill('150000');
      await rank.press('Enter');
      await started;
      await expect(board).toHaveAttribute('aria-busy', 'true');
      await expect(button(page, 'Step forward')).toBeDisabled();
      await expect(button(page, 'Play')).toBeDisabled();
      await page.keyboard.press('i');
      await page.keyboard.press('ArrowRight');
      await expect(board).toHaveAttribute('data-state', firstBoard);
      await expect(neighborhood(page)).toHaveAttribute('data-state', firstBoard);
      await expect(page.locator('.focus')).toHaveAttribute('inert', '');
      await expect(rank).toBeDisabled();
      await expect(rank).toHaveValue('1');
      expect(await picture()).toBe(before);
      await button(page, 'Previous inspected position').click();
      await expect(rank).toHaveValue('1');
      await expect(board).toHaveAttribute('aria-busy', 'false');
    });
    await button(page, 'Next board in group').click();
    await expect(rank).toHaveValue('2');
    const second = await checkIndexedBoard(page);
    await button(page, 'Network view').click();
    await expect(board).toHaveAttribute('data-state', second);
    await expect(marker(page)).toHaveAttribute('data-state', second);
    await page.keyboard.press('Escape');
    await expect(board).toHaveAttribute('data-state', saved);
    await expect(page.locator('.detail')).toHaveCount(0);
  },
);

test('a malformed page cannot replace the live game', { tag: '@indexed' }, async ({ page }) => {
  await page.route('**/atlas/pages', (route) => route.fulfill({ status: 200, body: 'bad' }));
  await openExplorer(page);

  await expect(page.getByText('Couldn’t read this part of the graph.')).toBeVisible();
  await expect(neighborhood(page)).toHaveAttribute('data-state', start);
  await button(page, 'Network view').click();
  await expect(marker(page)).toHaveAttribute('data-state', start);
});

test(
  'the overview accounts for every indexed position and draw',
  { tag: '@indexed' },
  async ({ page, request }) => {
    const manifest = await nativeIndex(request);
    await openNetwork(page);
    await expect(network(page).locator('[data-positions]')).toHaveCount(PARTITIONS);
    const nodes = await network(page)
      .locator('[data-positions]')
      .evaluateAll((nodes) =>
        nodes.reduce((n, e) => n + Number(e.getAttribute('data-positions')), 0),
      );
    const moves = await page
      .locator('.relations [data-moves]')
      .evaluateAll((paths) => paths.reduce((n, e) => n + Number(e.getAttribute('data-moves')), 0));
    expect(nodes).toBe(manifest.nodes);
    expect(moves).toBe(manifest.edges);
    await hoverTarget(button(page, 'About Tetris Atlas'));
    await expect(page.getByRole('dialog', { name: 'About Tetris Atlas' })).toContainText(
      nodes.toLocaleString('en-US'),
    );
  },
);

test(
  'Shift-click follows a real arrow in inspection without committing it',
  { tag: '@indexed' },
  async ({ page }) => {
    await openNetwork(page);

    await expect(network(page).locator('[data-positions]')).toHaveCount(PARTITIONS);
    await page.locator('.outgoing [data-piece=I] circle').click({ modifiers: ['Shift'] });
    await expect(neighborhood(page)).toHaveAttribute('data-state', '297X');
    await checkIndexedBoard(page);
    await expect(page.locator('.detail')).toHaveAttribute('data-live', 'false');
    await expect(button(page, 'Show current board')).toHaveCount(0);
    await button(page, 'Network view').click();
    await expect(marker(page)).toHaveAttribute('data-state', '297X');
    await button(page, 'Interactive').click();
    await expect(neighborhood(page)).toHaveAttribute('data-state', '297X');
    await checkIndexedBoard(page);
    await button(page, 'Previous inspected position').click();
    await expect(neighborhood(page)).toHaveAttribute('data-state', start);
    await expect(button(page, 'Back one piece')).toBeDisabled();
    await button(page, 'Network view').click();
    await expect(marker(page)).toHaveAttribute('data-state', start);
  },
);
